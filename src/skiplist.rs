//! 段内跳表（带 span 字段）—— O(log n) 排名查询
//!
//! 基于 William Pugh 的原始跳表论文 (1990)，增加 span 字段用于排名查询。
//!
//! 排序规则：score DESC 为主键，player_id ASC 为 tie-break
//! span[i] = 从当前节点到 forward[i] 之间跳过的节点数
//!
//! 复杂度：
//!   insert: O(log n) 期望
//!   remove: O(log n) 期望
//!   get_rank: O(log n)
//!   get_top_k: O(k)  — 遍历 level 0 前 K 个节点

use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use std::collections::HashMap;

// ─── 常量 ────────────────────────────────────────

/// 最大层级：2^20 ≈ 100 万节点/段，远超单段承载上限
const MAX_LEVEL: usize = 20;
/// 升级概率 p = 1/4（LevelDB / Redis 同款）
const LEVEL_P: f64 = 0.25;

// ─── 节点 ────────────────────────────────────────

struct Node {
    player_id: u64,
    score: u64,
    /// forward[i]: 第 i 层的下一个节点索引（0 = NIL）
    forward: [usize; MAX_LEVEL + 1],
    /// span[i]: 从本节点到 forward[i] 之间跳过的节点数
    span: [usize; MAX_LEVEL + 1],
}

// ─── 跳表 ────────────────────────────────────────

pub struct SkipList {
    nodes: Vec<Node>,                // nodes[0] = 哨兵头节点
    player_map: HashMap<u64, usize>, // player_id → node index
    level: usize,                    // 当前最大层级（不含头）
    rng: StdRng,
}

impl SkipList {
    pub fn new() -> Self {
        let mut nodes = Vec::new();
        // 哨兵头节点（index 0）
        nodes.push(Node {
            player_id: 0,
            score: 0,
            forward: [0; MAX_LEVEL + 1],
            span: [0; MAX_LEVEL + 1],
        });
        Self {
            nodes,
            player_map: HashMap::new(),
            level: 0,
            rng: StdRng::from_entropy(),
        }
    }

    pub fn len(&self) -> usize {
        self.player_map.len()
    }

    // ─── 随机层级（几何分布，p=0.25）─────────────

    fn random_level(&mut self) -> usize {
        let mut lvl = 0;
        while lvl < MAX_LEVEL && self.rng.gen_bool(LEVEL_P) {
            lvl += 1;
        }
        lvl
    }

    // ─── 插入 / 更新 ─────────────────────────────

    /// 插入或更新分数。已存在的 player_id 会先删除旧条目再插入。
    pub fn insert(&mut self, player_id: u64, score: u64) {
        self.remove(player_id);

        let mut update = [0usize; MAX_LEVEL + 1]; // 每层的前驱节点
        let mut rank = [0usize; MAX_LEVEL + 1];   // 从 head 到前驱的累计跨度
        let mut curr = 0; // head

        // 从最高层向下搜索插入位置
        for i in (0..=self.level).rev() {
            let start_rank = if i == self.level { 0 } else { rank[i + 1] };
            rank[i] = start_rank;

            loop {
                let next = self.nodes[curr].forward[i];
                if next == 0 {
                    break;
                }
                let n = &self.nodes[next];
                // 按 score DESC, player_id ASC 排序
                if n.score > score || (n.score == score && n.player_id < player_id) {
                    rank[i] += self.nodes[curr].span[i];
                    curr = next;
                } else {
                    break;
                }
            }
            update[i] = curr;
        }

        // 生成新节点
        let new_level = self.random_level();
        if new_level > self.level {
            for i in self.level + 1..=new_level {
                update[i] = 0;
                rank[i] = 0;
                self.nodes[0].span[i] = self.len();
            }
            self.level = new_level;
        }

        let idx = self.nodes.len();
        self.player_map.insert(player_id, idx);

        self.nodes.push(Node {
            player_id,
            score,
            forward: [0; MAX_LEVEL + 1],
            span: [0; MAX_LEVEL + 1],
        });

        // 插入链表，调整 span
        let rank0 = rank[0];
        for i in 0..=new_level {
            let prev = update[i];
            // 新节点继承前驱的 forward 和 span
            self.nodes[idx].forward[i] = self.nodes[prev].forward[i];
            // 新节点的 span = 前驱原 span - (rank0 - rank_i)
            self.nodes[idx].span[i] =
                self.nodes[prev].span[i].saturating_sub(rank0.saturating_sub(rank[i]));
            // 前驱指向新节点
            self.nodes[prev].forward[i] = idx;
            self.nodes[prev].span[i] = rank0.saturating_sub(rank[i]) + 1;
        }

        // 高层 span +1（新节点不参与高层，但"经过"了它）
        for i in new_level + 1..=self.level {
            self.nodes[update[i]].span[i] += 1;
        }
    }

    // ─── 删除 ────────────────────────────────────

    pub fn remove(&mut self, player_id: u64) -> bool {
        let node_idx = match self.player_map.remove(&player_id) {
            Some(idx) => idx,
            None => return false,
        };

        let score = self.nodes[node_idx].score;

        let mut update = [0usize; MAX_LEVEL + 1];
        let mut curr = 0;

        for i in (0..=self.level).rev() {
            loop {
                let next = self.nodes[curr].forward[i];
                if next == 0 {
                    break;
                }
                let n = &self.nodes[next];
                if n.score > score || (n.score == score && n.player_id < player_id) {
                    curr = next;
                } else {
                    break;
                }
            }
            update[i] = curr;
        }

        for i in 0..=self.level {
            let prev = update[i];
            if self.nodes[prev].forward[i] == node_idx {
                // 前驱正好指向要删除的节点
                // span_prev_new = span_prev + span_target - 1
                // 尾部节点 span_target 可能为 0，用 saturating 防溢出
                let target_span = self.nodes[node_idx].span[i];
                self.nodes[prev].span[i] = self.nodes[prev].span[i]
                    .saturating_add(target_span)
                    .saturating_sub(1);
                self.nodes[prev].forward[i] = self.nodes[node_idx].forward[i];
            } else if self.nodes[prev].forward[i] != 0 {
                // 前驱指向更远的节点，span 减 1
                self.nodes[prev].span[i] = self.nodes[prev].span[i].saturating_sub(1);
            }
        }

        // 收缩层级
        while self.level > 0 && self.nodes[0].forward[self.level] == 0 {
            self.level -= 1;
        }

        true
    }

    // ─── 查询排名 ────────────────────────────────

    /// 返回 0-indexed 排名（0 = 最高分）
    /// 算法：自顶向下搜索，遇到排名更高的节点就累加 span 并前进
    pub fn get_rank(&self, player_id: u64) -> Option<usize> {
        let &node_idx = self.player_map.get(&player_id)?;
        let target_score = self.nodes[node_idx].score;

        let mut rank = 0usize;
        let mut curr = 0usize;

        for i in (0..=self.level).rev() {
            loop {
                let next = self.nodes[curr].forward[i];
                if next == 0 {
                    break;
                }
                let n = &self.nodes[next];

                // 找到了目标节点
                if n.player_id == player_id {
                    // span[i] 包含目标自身，排名 = 已累计 + (span - 1)（前驱节点数）
                    rank += self.nodes[curr].span[i].saturating_sub(1);
                    return Some(rank);
                }

                // 下一个节点排名高于目标 → 前进
                if n.score > target_score
                    || (n.score == target_score && n.player_id < player_id)
                {
                    rank += self.nodes[curr].span[i];
                    curr = next;
                } else {
                    break;
                }
            }
        }
        // 理论上不走这里（player_map 有则链表必有）
        Some(rank)
    }

    // ─── Top-K 查询 ──────────────────────────────

    /// 返回分数最高的 K 项，按 score DESC 排序
    pub fn get_top_k(&self, k: usize) -> Vec<(u64, u64)> {
        let mut result = Vec::with_capacity(k);
        let mut curr = self.nodes[0].forward[0];
        while curr != 0 && result.len() < k {
            let n = &self.nodes[curr];
            result.push((n.player_id, n.score));
            curr = n.forward[0];
        }
        result
    }
}

// ─── 安全约束 ────────────────────────────────────

// 跳表不支持 Clone（StdRng 不可 Clone）
// Send + Sync 由内部结构保证（不使用 Rc/RefCell 等）

// ─── 测试 ────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_insert_and_rank() {
        let mut sl = SkipList::new();
        sl.insert(1, 100);
        sl.insert(2, 200);
        sl.insert(3, 150);

        assert_eq!(sl.get_rank(2), Some(0)); // 最高分
        assert_eq!(sl.get_rank(3), Some(1));
        assert_eq!(sl.get_rank(1), Some(2));
    }

    #[test]
    fn test_top_k() {
        let mut sl = SkipList::new();
        for i in 0..100u64 {
            sl.insert(i, i * 10);
        }
        let top = sl.get_top_k(5);
        assert_eq!(top.len(), 5);
        assert_eq!(top[0], (99, 990)); // 最高分
        assert_eq!(top[4], (95, 950));
    }

    #[test]
    fn test_update_score() {
        let mut sl = SkipList::new();
        sl.insert(1, 100);
        assert_eq!(sl.get_rank(1), Some(0));
        assert_eq!(sl.len(), 1);

        sl.insert(1, 50); // 降分
        assert_eq!(sl.get_rank(1), Some(0)); // 仍然是唯一的
        assert_eq!(sl.len(), 1); // 不会重复

        sl.insert(2, 200);
        assert_eq!(sl.get_rank(1), Some(1)); // 被挤到第 2
    }

    #[test]
    fn test_tie_breaking() {
        let mut sl = SkipList::new();
        sl.insert(2, 100);
        sl.insert(1, 100); // 同分，pid 小的排名靠前
        assert_eq!(sl.get_rank(1), Some(0));
        assert_eq!(sl.get_rank(2), Some(1));
    }

    #[test]
    fn test_large_scale() {
        let mut sl = SkipList::new();
        let n = 10_000u64;
        for i in 0..n {
            sl.insert(i, n - i); // 降序分数: 玩家0=最高分, 玩家9999=最低分
        }
        assert_eq!(sl.len(), n as usize);
        // 玩家 0 分数 10000，应排第 0 名
        assert_eq!(sl.get_rank(0), Some(0));
        // 玩家 9999 分数 1，应排第 9999 名（末位）
        assert_eq!(sl.get_rank(9999), Some(9999));
        // Top-10 验证
        let top = sl.get_top_k(10);
        assert_eq!(top[0], (0, 10000));
        assert_eq!(top[9], (9, 9991));
    }

    #[test]
    fn test_remove_and_rank() {
        let mut sl = SkipList::new();
        sl.insert(1, 300);
        sl.insert(2, 200);
        sl.insert(3, 100);

        assert!(sl.remove(2));
        assert_eq!(sl.len(), 2);
        assert_eq!(sl.get_rank(1), Some(0));
        assert_eq!(sl.get_rank(3), Some(1));
        assert_eq!(sl.get_rank(2), None);
    }
}
