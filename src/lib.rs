//! 共享内存分段锁排行榜 — 最小验证 Demo
//!
//! 架构：1024 分段，每段 RwLock<BTreeMap<u64, u64>>
//! 分段寻址：hash >> 54（高 10 位决定分段，位运算 O(1)）
//!
//! 同时提供全局单锁版本用于对比

use std::collections::BTreeMap;
use std::sync::RwLock;

// ─── 常量 ────────────────────────────────────────

use std::sync::atomic::{AtomicU64, Ordering};

pub const SEGMENT_BITS: u32 = 10;
pub const SEGMENT_COUNT: usize = 1 << SEGMENT_BITS; // 1024

// ─── 分段锁排行榜 ────────────────────────────────

pub struct SegmentedRanking {
    segments: Vec<RwLock<BTreeMap<u64, u64>>>, // player_id -> score (per segment)
    sizes: Vec<AtomicU64>,                      // 无锁段大小缓存（避免 get_rank 时遍历 1024 把锁）
}

impl SegmentedRanking {
    pub fn new() -> Self {
        Self {
            segments: (0..SEGMENT_COUNT)
                .map(|_| RwLock::new(BTreeMap::new()))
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

    /// 写入分数（只锁一个分段）
    pub fn update_score(&self, player_id: u64, score: u64) {
        let seg = Self::segment_id(player_id);
        let mut map = self.segments[seg].write().unwrap();
        let is_new = !map.contains_key(&player_id);
        map.insert(player_id, score);
        if is_new {
            self.sizes[seg].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// 查询排名
    /// 排名 = 段内排名 + 所有更高 hash 分段的节点总数
    pub fn get_rank(&self, player_id: u64) -> Option<usize> {
        let seg = Self::segment_id(player_id);
        let map = self.segments[seg].read().unwrap();

        let my_score = *map.get(&player_id)?;

        // 段内排名：比"我的分数"高的玩家数
        let local_rank = map.iter()
            .filter(|(&pid, &s)| s > my_score || (s == my_score && pid < player_id))
            .count();

        // 高分段节点数：读 AtomicU64 数组，零锁开销
        let higher_count: usize = self.sizes[seg + 1..]
            .iter()
            .map(|s| s.load(Ordering::Relaxed) as usize)
            .sum();

        Some(local_rank + higher_count)
    }

    /// 获取 Top-K
    pub fn get_top_k(&self, k: usize) -> Vec<(u64, u64)> {
        let mut all: Vec<(u64, u64)> = self.segments
            .iter()
            .flat_map(|s| {
                let map = s.read().unwrap();
                map.iter()
                    .map(|(&pid, &score)| (pid, score))
                    .collect::<Vec<_>>()
            })
            .collect();

        all.sort_by(|a, b| b.1.cmp(&a.1));
        all.truncate(k);
        all
    }

    pub fn total_entries(&self) -> usize {
        self.sizes.iter().map(|s| s.load(Ordering::Relaxed) as usize).sum()
    }
}

// ─── 全局单锁排行榜（对比基线）───────────────────

pub struct GlobalLockRanking {
    map: RwLock<BTreeMap<u64, u64>>,
}

impl GlobalLockRanking {
    pub fn new() -> Self {
        Self { map: RwLock::new(BTreeMap::new()) }
    }

    pub fn update_score(&self, player_id: u64, score: u64) {
        let mut map = self.map.write().unwrap();
        map.insert(player_id, score);
    }

    pub fn get_rank(&self, player_id: u64) -> Option<usize> {
        let map = self.map.read().unwrap();
        let my_score = *map.get(&player_id)?;
        let rank = map.iter().filter(|(_, &s)| s > my_score).count();
        Some(rank)
    }

    pub fn get_top_k(&self, k: usize) -> Vec<(u64, u64)> {
        let map = self.map.read().unwrap();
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
        // 验证分段寻址的确定性
        let a = SegmentedRanking::segment_id(42);
        let b = SegmentedRanking::segment_id(42);
        assert_eq!(a, b);

        // 验证分布（不会全部落到同一个分段）
        let mut counts = vec![0u32; SEGMENT_COUNT];
        for i in 0..100000u64 {
            counts[SegmentedRanking::segment_id(i)] += 1;
        }
        let empty = counts.iter().filter(|&&c| c == 0).count();
        assert!(empty < SEGMENT_COUNT / 10, "too many empty segments: {empty}");
    }

    #[test]
    fn test_basic_operations() {
        let rank = SegmentedRanking::new();
        rank.update_score(1, 100);
        rank.update_score(2, 200);
        rank.update_score(3, 150);

        assert_eq!(rank.get_rank(2), Some(0)); // 最高分排第 0
        assert_eq!(rank.get_rank(3), Some(1));
        assert_eq!(rank.get_rank(1), Some(2));

        let top = rank.get_top_k(2);
        assert_eq!(top, vec![(2, 200), (3, 150)]);
    }
}
