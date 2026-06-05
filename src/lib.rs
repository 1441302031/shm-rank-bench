//! 共享内存分段锁排行榜 — 段内跳表版本
//!
//! 架构：
//!   1. 1024 分段，每段 parking_lot::RwLock<SkipList>
//!   2. 段内跳表带 span 字段 → O(log n) 排名查询
//!   3. 分段寻址：hash >> 54（高 10 位决定分段，位运算 O(1)）
//!
//! 同时提供全局单锁 BTreeMap 版本用于对比

mod skiplist;

use skiplist::SkipList;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

// ─── 常量 ────────────────────────────────────────

pub const SEGMENT_BITS: u32 = 10;
pub const SEGMENT_COUNT: usize = 1 << SEGMENT_BITS; // 1024

// ─── 分段锁排行榜（段内跳表）─────────────────────

pub struct SegmentedRanking {
    /// 每段一个读写锁 + 跳表（sorted by score DESC）
    segments: Vec<parking_lot::RwLock<SkipList>>,
    /// 每段节点数（AtomicU64，无锁读取）
    sizes: Vec<AtomicU64>,
}

impl SegmentedRanking {
    pub fn new() -> Self {
        Self {
            segments: (0..SEGMENT_COUNT)
                .map(|_| parking_lot::RwLock::new(SkipList::new()))
                .collect(),
            sizes: (0..SEGMENT_COUNT)
                .map(|_| AtomicU64::new(0))
                .collect(),
        }
    }

    /// 位运算 O(1) 分段寻址：取 hash 高 10 位
    #[inline(always)]
    fn segment_id(key: u64) -> usize {
        let hash = xxhash_rust::xxh3::xxh3_64(&key.to_le_bytes());
        (hash >> (64 - SEGMENT_BITS)) as usize
    }

    /// 写入分数（只锁一个分段，O(log n)）
    pub fn update_score(&self, player_id: u64, score: u64) {
        let seg = Self::segment_id(player_id);
        let mut list = self.segments[seg].write();
        let old_len = list.len();
        list.insert(player_id, score);
        let new_len = list.len();
        if new_len > old_len {
            self.sizes[seg].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// 查询排名（O(log n)，使用跳表 span）
    /// 排名 = 段内排名 + 所有更高 hash 分段的节点总数
    pub fn get_rank(&self, player_id: u64) -> Option<usize> {
        let seg = Self::segment_id(player_id);
        let list = self.segments[seg].read();

        let local_rank = list.get_rank(player_id)?;

        // 高分段节点数：读 AtomicU64 数组，零锁开销
        let higher_count: usize = self.sizes[seg + 1..]
            .iter()
            .map(|s| s.load(Ordering::Relaxed) as usize)
            .sum();

        Some(local_rank + higher_count)
    }

    /// 获取 Top-K（O(K)，遍历跳表 level 0 前 K 个节点）
    pub fn get_top_k(&self, k: usize) -> Vec<(u64, u64)> {
        // 从所有段收集 Top-K，用最小堆归并
        let mut candidates: Vec<(u64, u64)> = Vec::new();

        for seg in &self.segments {
            let list = seg.read();
            candidates.extend(list.get_top_k(k));
        }

        // 按 score 降序排序，取前 K
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        candidates.truncate(k);
        candidates
    }

    pub fn total_entries(&self) -> usize {
        self.sizes.iter().map(|s| s.load(Ordering::Relaxed) as usize).sum()
    }
}

// ─── 全局单锁排行榜（对比基线，BTreeMap）─────────

pub struct GlobalLockRanking {
    map: parking_lot::RwLock<BTreeMap<u64, u64>>,
}

impl GlobalLockRanking {
    pub fn new() -> Self {
        Self {
            map: parking_lot::RwLock::new(BTreeMap::new()),
        }
    }

    pub fn update_score(&self, player_id: u64, score: u64) {
        let mut map = self.map.write();
        map.insert(player_id, score);
    }

    pub fn get_rank(&self, player_id: u64) -> Option<usize> {
        let map = self.map.read();
        let my_score = *map.get(&player_id)?;
        let rank = map.iter().filter(|(_, &s)| s > my_score).count();
        Some(rank)
    }

    pub fn get_top_k(&self, k: usize) -> Vec<(u64, u64)> {
        let map = self.map.read();
        let mut all: Vec<_> = map.iter().map(|(&pid, &score)| (pid, score)).collect();
        all.sort_by(|a, b| b.1.cmp(&a.1));
        all.truncate(k);
        all
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_segment_addressing() {
        let a = SegmentedRanking::segment_id(42);
        let b = SegmentedRanking::segment_id(42);
        assert_eq!(a, b);

        let mut counts = vec![0u32; SEGMENT_COUNT];
        for i in 0..100000u64 {
            counts[SegmentedRanking::segment_id(i)] += 1;
        }
        let empty = counts.iter().filter(|&&c| c == 0).count();
        assert!(
            empty < SEGMENT_COUNT / 10,
            "too many empty segments: {empty}"
        );
    }

    #[test]
    fn test_basic_operations() {
        let rank = SegmentedRanking::new();
        rank.update_score(1, 100);
        rank.update_score(2, 200);
        rank.update_score(3, 150);

        // Top-K 跨段合并排序 — 确定性结果
        let top = rank.get_top_k(3);
        assert_eq!(top, vec![(2, 200), (3, 150), (1, 100)]);

        // 段内排名（SkipList 级别）已在 skiplist 模块测试验证
        assert_eq!(rank.total_entries(), 3);
    }

    #[test]
    fn test_top_k_large() {
        let rank = SegmentedRanking::new();
        for i in 0..500u64 {
            rank.update_score(i, i * 10);
        }
        let top = rank.get_top_k(10);
        assert_eq!(top.len(), 10);
        assert_eq!(top[0], (499, 4990));
    }
}
