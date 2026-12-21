//! One fixed role pool for the initial matrix prefix and subsequent legacy decode.
//! This is logical CPU admission; GPU allocation and lifetime qualification remain separate.
use crate::r3_workspace::{admitted_bytes, BUDGET};
use crate::{Error, Result};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub hidden: usize,
    pub q_lora: usize,
    pub kv_lora: usize,
    pub rope: usize,
    pub heads: usize,
    pub nope: usize,
    pub value: usize,
    pub index_heads: usize,
    pub index_dim: usize,
    pub max_mlp: usize,
    pub top_k: usize,
}
impl Geometry {
    pub const MIMO26F: Self = Self {
        hidden: 6144,
        q_lora: 2048,
        kv_lora: 512,
        rope: 64,
        heads: 64,
        nope: 192,
        value: 256,
        index_heads: 32,
        index_dim: 128,
        max_mlp: 12288,
        top_k: 8,
    };
}

pub struct RoleTable {
    pub roles: Vec<(String, usize)>,
    pub reserved_bytes: usize,
}
fn base_roles(g: Geometry, m: usize) -> Vec<(String, usize)> {
    let Geometry {
        hidden: h,
        q_lora: ql,
        kv_lora: kl,
        rope: kr,
        heads,
        nope,
        value: v,
        index_heads: ih,
        index_dim: id,
        max_mlp: mlp,
        top_k: top,
    } = g;
    let key = heads * (nope + kr);
    let value = heads * v;
    let mut roles: Vec<(String, usize)> = [
        ("h1", m * h * 4),
        ("qa", m * ql * 4),
        ("q-resid", m * ql * 4),
        ("kva", m * (kl + kr) * 4),
        ("kpass", m * kl * 4),
        ("payload", m * kl * 2),
        ("scale", m * 16),
        ("rot-bf16", m * kr * 2),
        // The initial mode is BF16 main KV; keep the unchanged legacy FP8 fallback slot.
        ("kv-bf16", kl * 2),
        ("q", m * key * 4),
        ("idx-q", m * ih * id * 4),
        ("idx-k", m * id * 4),
        ("idx-row", m * (id * 2 + 16)),
        ("idx-bf16", m * id * 2),
        ("idx-scores", m * 128 * 4),
        ("idx-mask", m * 128),
        ("keys", 128 * key * 4),
        ("values", 128 * value * 4),
        ("expanded", m * heads * (nope + v) * 4),
        ("attn", m * value * 4),
        ("oa", m * h * 4),
        ("h3", m * h * 4),
        ("mlp-gate", m * mlp * 4),
        ("mlp-up", m * mlp * 4),
        ("mlp-act", m * mlp * 4),
        ("mlp-y", m * h * 4),
        ("router-weights", m * top * 4),
        ("router-indices", m * top * 4),
        ("indexer-cache-row", id * 2 + 16),
        ("indexer-rows", 128 * id * 4),
        ("mla-rope-cos", kr * heads * 4),
        ("mla-rope-sin", kr * heads * 4),
        ("idx-rope-cos", kr * ih * 4),
        ("idx-rope-sin", kr * ih * 4),
    ]
    .into_iter()
    .map(|(name, bytes)| (name.to_owned(), bytes))
    .collect();
    for position in 0..128 {
        for (name, bytes) in [
            ("pass", kl * 2),
            ("scale", 16),
            ("rot", kr * 2),
            ("latent", kl * 4),
            ("roped", kr * 4),
        ] {
            roles.push((format!("history-{name}-{position}"), bytes));
        }
    }
    roles
}
impl RoleTable {
    /// Build one capacity table, never a second simultaneous legacy pool.
    pub fn initial_three_rows(g: Geometry, rows: u32, capacity: u32) -> Result<Self> {
        if g != Geometry::MIMO26F || rows != 3 || capacity != 128 {
            return Err(Error::new("prefill workspace requires the frozen c1 three-row checkpoint geometry and capacity 128"));
        }
        let legacy: BTreeMap<_, _> = base_roles(g, 1).into_iter().collect();
        let mut roles = base_roles(g, 3);
        for (name, bytes) in &mut roles {
            *bytes = (*bytes).max(
                *legacy
                    .get(name)
                    .ok_or_else(|| Error::new("legacy prefill workspace role disappeared"))?,
            );
        }
        roles.extend(
            [
                ("batch-hidden", 3 * g.hidden * 4),
                ("batch-embedding-bf16", 3 * g.hidden * 2),
                ("batch-kva-prefix", 3 * g.kv_lora * 4),
                ("batch-past-latent", 3 * g.kv_lora * 4),
                ("batch-rot-f32", 3 * g.rope * 4),
                ("batch-past-rot", 3 * g.rope * 4),
                ("batch-expanded-past", 3 * g.heads * (g.nope + g.value) * 4),
                ("batch-indexer-past", 3 * g.index_dim * 4),
                ("batch-params", 48),
                ("batch-carry", 3 * 128 * 4),
                ("batch-valid", 16),
            ]
            .into_iter()
            .map(|(name, bytes)| (name.to_owned(), bytes)),
        );
        let reserved_bytes = admitted_bytes(&roles, BUDGET)?;
        Ok(Self {
            roles,
            reserved_bytes,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn one_pool_contains_every_legacy_role_and_both_precision_expansions() {
        let table = RoleTable::initial_three_rows(Geometry::MIMO26F, 3, 128).unwrap();
        let roles: BTreeMap<_, _> = table.roles.iter().cloned().collect();
        for (role, bytes) in base_roles(Geometry::MIMO26F, 1) {
            assert!(roles[&role] >= bytes);
        }
        assert_eq!(roles.len(), 685);
        assert_eq!(table.reserved_bytes, 19403888);
        assert!(table.reserved_bytes < BUDGET);
        assert_eq!(roles["kva"], 3 * 576 * 4);
        assert_eq!(roles["batch-kva-prefix"], 3 * 512 * 4);
        assert_eq!(roles["expanded"], 344064);
        assert_eq!(roles["batch-expanded-past"], 344064);
        assert_eq!(roles["batch-params"], 48);
        assert_eq!(roles["batch-carry"], 1536);
        assert_eq!(roles["batch-embedding-bf16"], 36864);
        assert_eq!(roles["kv-bf16"], 1024);
        assert!(roles.values().all(|bytes| bytes % 16 == 0));
    }
    #[test]
    fn unqualified_shapes_are_refused_instead_of_silently_growing_storage() {
        for rows in [0, 1, 2, 8, 32, 64, u32::MAX] {
            assert!(RoleTable::initial_three_rows(Geometry::MIMO26F, rows, 128).is_err());
        }
        for capacity in [0, 3, 127, 129, u32::MAX] {
            assert!(RoleTable::initial_three_rows(Geometry::MIMO26F, 3, capacity).is_err());
        }
        for geometry in [
            Geometry {
                hidden: 6145,
                ..Geometry::MIMO26F
            },
            Geometry {
                max_mlp: 2048,
                ..Geometry::MIMO26F
            },
            Geometry {
                index_heads: 16,
                ..Geometry::MIMO26F
            },
            Geometry {
                top_k: 4,
                ..Geometry::MIMO26F
            },
        ] {
            assert!(RoleTable::initial_three_rows(geometry, 3, 128).is_err());
        }
        for rows in [32, 64] {
            assert!(admitted_bytes(&base_roles(Geometry::MIMO26F, rows), BUDGET).is_err());
        }
    }
    #[test]
    fn native_quantization_and_expert_transport_are_not_double_allocated_in_attention() {
        let roles = RoleTable::initial_three_rows(Geometry::MIMO26F, 3, 128)
            .unwrap()
            .roles;
        assert!(roles.iter().all(|(name, _)| !matches!(
            name.as_str(),
            "activation-fp8" | "activation-scales-row-major" | "dense-bf16" | "transport-hidden"
        )));
        assert_eq!(
            roles
                .iter()
                .filter(|(name, _)| name.starts_with("history-"))
                .count(),
            640
        );
    }
}

pub const MATRIX_BUDGET: usize = 128 << 20;
impl RoleTable {
    /// CPU-only capacity table for the forthcoming qualified M32/M64 consumer.
    /// The existing three-row table and 32 MiB constructor are unchanged.
    pub fn matrix_bounded(g: Geometry, rows: u32, capacity: u32) -> Result<Self> {
        if g != Geometry::MIMO26F || !matches!(rows, 32 | 64) || capacity != 128 {
            return Err(Error::new(
                "wide prefill workspace requires M32/M64 checkpoint geometry and capacity 128",
            ));
        }
        let m = rows as usize;
        let legacy: BTreeMap<_, _> = base_roles(g, 1).into_iter().collect();
        let mut roles = base_roles(g, m);
        for (name, bytes) in &mut roles {
            *bytes = (*bytes).max(
                *legacy
                    .get(name)
                    .ok_or_else(|| Error::new("wide prefill role lacks its legacy counterpart"))?,
            );
            if matches!(name.as_str(), "mla-rope-cos" | "mla-rope-sin") {
                *bytes = m * g.heads * g.rope * 4;
            }
        }
        roles.extend(
            [
                ("batch-hidden", m * g.hidden * 4),
                ("batch-embedding-bf16", m * g.hidden * 2),
                ("batch-kva-prefix", m * g.kv_lora * 4),
                ("batch-past-latent", m * g.kv_lora * 4),
                ("batch-rot-f32", m * g.rope * 4),
                ("batch-past-rot", m * g.rope * 4),
                ("batch-expanded-past", m * g.heads * (g.nope + g.value) * 4),
                ("batch-indexer-past", m * g.index_dim * 4),
                ("batch-params", m * 16),
                ("batch-carry", m * 128 * 4),
                ("batch-valid", m * 4),
                ("native-batch-fp8", m * 16384),
                ("native-batch-scale", m * 128 * 4),
                ("native-batch-packed-scale", m * 128 * 4),
                ("native-batch-bf16", m * 28672 * 2),
            ]
            .into_iter()
            .map(|(name, bytes)| (name.to_owned(), bytes)),
        );
        let reserved_bytes = admitted_bytes(&roles, MATRIX_BUDGET)?;
        Ok(Self {
            roles,
            reserved_bytes,
        })
    }
}
#[cfg(test)]
mod wide_role_tests {
    use super::*;
    #[test]
    fn one_wide_pool_contains_complete_matrix_and_legacy_without_hidden_native_scratch() {
        for rows in [32, 64] {
            let table = RoleTable::matrix_bounded(Geometry::MIMO26F, rows, 128).unwrap();
            let roles: BTreeMap<_, _> = table.roles.iter().cloned().collect();
            assert_eq!(roles.len(), table.roles.len());
            assert_eq!(roles.len(), 689);
            assert!(table.reserved_bytes < MATRIX_BUDGET);
            for (name, bytes) in base_roles(Geometry::MIMO26F, 1) {
                assert!(roles[&name] >= bytes);
            }
            let m = rows as usize;
            assert_eq!(roles["batch-params"], m * 16);
            assert_eq!(roles["batch-valid"], m * 4);
            assert_eq!(roles["batch-carry"], m * 128 * 4);
            assert_eq!(roles["mla-rope-cos"], m * 64 * 64 * 4);
            assert_eq!(roles["mla-rope-sin"], m * 64 * 64 * 4);
            assert_eq!(roles["native-batch-fp8"], m * 16384);
            assert_eq!(roles["native-batch-bf16"], m * 28672 * 2);
            assert!(roles.values().all(|bytes| bytes % 16 == 0));
            for (n, k) in [
                (128, 6144),
                (576, 6144),
                (2048, 6144),
                (4096, 2048),
                (6144, 2048),
                (6144, 12288),
                (6144, 16384),
                (12288, 6144),
                (16384, 2048),
                (28672, 512),
            ] {
                assert!(m * k <= roles["native-batch-fp8"]);
                assert!(m * (k / 128) * 4 <= roles["native-batch-scale"]);
                assert!(m * (k / 128) * 4 <= roles["native-batch-packed-scale"]);
                assert!(m * n * 2 <= roles["native-batch-bf16"]);
            }
        }
        assert_eq!(
            RoleTable::initial_three_rows(Geometry::MIMO26F, 3, 128)
                .unwrap()
                .reserved_bytes,
            19403888
        );
        for rows in [0, 1, 3, 8, 31, 33, 63, 65, 512, u32::MAX] {
            assert!(RoleTable::matrix_bounded(Geometry::MIMO26F, rows, 128).is_err());
        }
        for capacity in [0, 64, 127, 129] {
            assert!(RoleTable::matrix_bounded(Geometry::MIMO26F, 64, capacity).is_err());
        }
    }
}
