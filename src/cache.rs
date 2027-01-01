use crate::query::Predicate;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CacheKey {
    pub segment_id: u64,
    pub predicate: Predicate,
}

#[derive(Debug, Clone, Copy)]
pub struct CachePolicy {
    pub max_bytes: usize,
    /// Minimum observations before admitting a bitmap into the cache.
    /// Set to `1` to persist on first miss, or `2` to filter one-hit wonders.
    pub min_hits_to_admit: u64,
}

impl Default for CachePolicy {
    fn default() -> Self {
        Self {
            max_bytes: 512 * 1024 * 1024, // 512 MB default
            min_hits_to_admit: 1,
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub admissions: u64,
    pub evictions: u64,
    pub entries: usize,
    pub used_bytes: usize,
}

struct CacheEntry<B> {
    bitmap: B,
    byte_len: usize,
    bytes_saved_per_scan: usize,
    hits: u64,
    last_access_tick: u64,
}

/// Predicate bitmap cache with bounded memory budget, admission filtering,
/// and cost-weighted eviction (`hits * bytes_saved_per_scan`, LRU tie-break).
pub struct BitmapCache<B> {
    policy: CachePolicy,
    entries: HashMap<CacheKey, CacheEntry<B>>,
    seen_counts: HashMap<CacheKey, u64>,
    used_bytes: usize,
    tick: u64,
    stats: CacheStats,
}

impl<B> BitmapCache<B> {
    pub fn new(policy: CachePolicy) -> Self {
        Self {
            policy,
            entries: HashMap::new(),
            seen_counts: HashMap::new(),
            used_bytes: 0,
            tick: 0,
            stats: CacheStats::default(),
        }
    }

    pub fn policy(&self) -> CachePolicy {
        self.policy
    }

    pub fn stats(&self) -> CacheStats {
        CacheStats {
            entries: self.entries.len(),
            used_bytes: self.used_bytes,
            ..self.stats
        }
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.seen_counts.clear();
        self.used_bytes = 0;
        self.stats = CacheStats::default();
    }

    /// Look up a cached bitmap without recording a miss in `stats` (used for speculative
    /// fast-path cache resolution before parallel fallback).
    pub fn get_if_present(&mut self, key: &CacheKey) -> Option<&B> {
        if let Some(entry) = self.entries.get_mut(key) {
            self.tick += 1;
            entry.hits += 1;
            entry.last_access_tick = self.tick;
            self.stats.hits += 1;
            Some(&entry.bitmap)
        } else {
            None
        }
    }

    pub fn get(&mut self, key: &CacheKey) -> Option<&B> {
        self.tick += 1;
        if let Some(entry) = self.entries.get_mut(key) {
            entry.hits += 1;
            entry.last_access_tick = self.tick;
            self.stats.hits += 1;
            Some(&entry.bitmap)
        } else {
            self.stats.misses += 1;
            None
        }
    }

    /// Record a miss and check whether this predicate meets the admission threshold.
    pub fn record_miss_and_should_admit(&mut self, key: &CacheKey) -> bool {
        let count = self.seen_counts.entry(key.clone()).or_insert(0);
        *count += 1;
        *count >= self.policy.min_hits_to_admit
    }

    /// Insert a bitmap into the cache, evicting lowest-value entries if needed.
    pub fn insert(
        &mut self,
        key: CacheKey,
        bitmap: B,
        byte_len: usize,
        bytes_saved_per_scan: usize,
    ) -> bool {
        if byte_len > self.policy.max_bytes {
            return false;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.used_bytes -= old.byte_len;
        }
        while self.used_bytes + byte_len > self.policy.max_bytes {
            if !self.evict_one() {
                return false;
            }
        }
        self.tick += 1;
        self.entries.insert(
            key,
            CacheEntry {
                bitmap,
                byte_len,
                bytes_saved_per_scan: bytes_saved_per_scan.max(1),
                hits: 1,
                last_access_tick: self.tick,
            },
        );
        self.used_bytes += byte_len;
        self.stats.admissions += 1;
        true
    }

    /// Return up to `k` hottest cached predicates for a segment, ordered by
    /// cost-weighted value (`hits * bytes_saved_per_scan`, tie-broken by recency).
    /// Used by `OPTIMIZE` to pre-warm replacement segments before manifest swap.
    pub fn top_k_predicates_for_segment(&self, segment_id: u64, k: usize) -> Vec<Predicate> {
        if k == 0 {
            return Vec::new();
        }
        let mut ranked: Vec<((u64, u64), &Predicate)> = self
            .entries
            .iter()
            .filter(|(key, _)| key.segment_id == segment_id)
            .map(|(key, entry)| {
                let score = entry.hits.saturating_mul(entry.bytes_saved_per_scan as u64);
                ((score, entry.last_access_tick), &key.predicate)
            })
            .collect();
        ranked.sort_by(|a, b| b.0.cmp(&a.0));
        ranked
            .into_iter()
            .take(k)
            .map(|(_, pred)| pred.clone())
            .collect()
    }

    /// Reclaim all cached bitmaps belonging to a retired immutable segment.
    pub fn evict_segment(&mut self, segment_id: u64) {
        self.entries.retain(|k, v| {
            if k.segment_id == segment_id {
                self.used_bytes -= v.byte_len;
                self.stats.evictions += 1;
                false
            } else {
                true
            }
        });
        self.seen_counts.retain(|k, _| k.segment_id != segment_id);
    }

    fn evict_one(&mut self) -> bool {
        let victim = self
            .entries
            .iter()
            .min_by_key(|(_, e)| {
                let value_score = e.hits.saturating_mul(e.bytes_saved_per_scan as u64);
                (value_score, e.last_access_tick)
            })
            .map(|(k, _)| k.clone());

        if let Some(k) = victim {
            if let Some(removed) = self.entries.remove(&k) {
                self.used_bytes -= removed.byte_len;
                self.stats.evictions += 1;
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::query::CompareOp;

    fn pred(col: &str, v: u64) -> CacheKey {
        CacheKey {
            segment_id: 1,
            predicate: Predicate::Int {
                column: col.to_string(),
                op: CompareOp::GtEq,
                value: v,
                high: None,
            },
        }
    }

    #[test]
    fn cost_weighted_eviction_prefers_wide_columns() {
        let mut cache = BitmapCache::new(CachePolicy {
            max_bytes: 200,
            min_hits_to_admit: 1,
        });
        let k_u8 = pred("age", 30);
        let k_u32 = pred("income", 100_000);
        let k_u64 = pred("big", 42);

        cache.insert(k_u8.clone(), "age_bm", 100, 8);
        cache.insert(k_u32.clone(), "inc_bm", 100, 32);
        // Inserting third entry should evict k_u8 (lowest bytes_saved_per_scan).
        cache.insert(k_u64.clone(), "big_bm", 100, 64);

        assert!(cache.get(&k_u8).is_none());
        assert!(cache.get(&k_u32).is_some());
        assert!(cache.get(&k_u64).is_some());
        assert_eq!(cache.stats().evictions, 1);
    }
}
