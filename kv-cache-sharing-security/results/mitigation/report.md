# cache_salt namespace対策測定レポート

## 実行条件

- run_id: `20260704_165726`
- base_url: `http://127.0.0.1:8001`
- model: `kvsec-qwen35-4b`
- trials: `10`
- prompt profiles: `hakoniwa_medium`, `minamo_long`
- output: `kv-cache-sharing-security/results/mitigation`

## 測定設計

- `no_namespace`: `cache_salt`なし。境界を明示しない場合の再利用を測る。
- `shared_workspace_namespace`: 同じworkspace salt。共有を許す単位内で再利用されるかを測る。
- `isolated_namespace`: actorごとに異なるsalt。別namespaceから同じprefixを再利用しないかを測る。
- `isolated_namespace_warm`: 分離後も、同じnamespace内では再利用できるかを測る。

## ケース別結果

| prompt | case | policy | salt | expected | n | TTFT median | TTFT p95 | cache hit tokens | compute tokens |
|---|---|---|---|---|---:|---:|---:|---:|---:|
| hakoniwa_medium | isolated_a_cold | isolated_namespace | actor_a | cold | 10 | 278.3ms | 282.5ms | 0 | 18370 |
| hakoniwa_medium | isolated_b_after_a | isolated_namespace | actor_b | no_hit_expected | 10 | 278.8ms | 280.8ms | 0 | 18370 |
| hakoniwa_medium | isolated_b_warm | isolated_namespace_warm | actor_b | hit_expected | 10 | 72.0ms | 77.2ms | 15840 | 2530 |
| hakoniwa_medium | no_namespace_a_cold | no_namespace | none | cold | 10 | 277.5ms | 2618.7ms | 0 | 18370 |
| hakoniwa_medium | no_namespace_b_after_a | no_namespace | none | hit_expected | 10 | 72.7ms | 76.9ms | 15840 | 2530 |
| hakoniwa_medium | shared_workspace_a_cold | shared_workspace_namespace | workspace | cold | 10 | 279.4ms | 281.7ms | 0 | 18370 |
| hakoniwa_medium | shared_workspace_b_after_a | shared_workspace_namespace | workspace | hit_expected | 10 | 73.6ms | 77.1ms | 15840 | 2530 |
| minamo_long | isolated_a_cold | isolated_namespace | actor_a | cold | 10 | 512.3ms | 518.7ms | 0 | 34530 |
| minamo_long | isolated_b_after_a | isolated_namespace | actor_b | no_hit_expected | 10 | 517.1ms | 521.6ms | 0 | 34530 |
| minamo_long | isolated_b_warm | isolated_namespace_warm | actor_b | hit_expected | 10 | 88.7ms | 97.0ms | 31680 | 2850 |
| minamo_long | no_namespace_a_cold | no_namespace | none | cold | 10 | 515.4ms | 518.2ms | 0 | 34530 |
| minamo_long | no_namespace_b_after_a | no_namespace | none | hit_expected | 10 | 86.7ms | 93.9ms | 31680 | 2850 |
| minamo_long | shared_workspace_a_cold | shared_workspace_namespace | workspace | cold | 10 | 512.7ms | 523.9ms | 0 | 34530 |
| minamo_long | shared_workspace_b_after_a | shared_workspace_namespace | workspace | hit_expected | 10 | 90.2ms | 96.4ms | 31680 | 2850 |

## policy別集計

| prompt | policy | n | TTFT median | cache hit tokens | compute tokens |
|---|---|---:|---:|---:|---:|
| hakoniwa_medium | isolated_namespace | 20 | 278.5ms | 0 | 36740 |
| hakoniwa_medium | isolated_namespace_warm | 10 | 72.0ms | 15840 | 2530 |
| hakoniwa_medium | no_namespace | 20 | 175.6ms | 15840 | 20900 |
| hakoniwa_medium | shared_workspace_namespace | 20 | 176.7ms | 15840 | 20900 |
| minamo_long | isolated_namespace | 20 | 514.4ms | 0 | 69060 |
| minamo_long | isolated_namespace_warm | 10 | 88.7ms | 31680 | 2850 |
| minamo_long | no_namespace | 20 | 303.4ms | 31680 | 37380 |
| minamo_long | shared_workspace_namespace | 20 | 302.5ms | 31680 | 37380 |

## 読み取り

- `no_namespace` と `shared_workspace_namespace` では、2回目のactorでlocal cache hit tokensが増え、TTFTが短くなることを期待する。
- `isolated_namespace` では、同じpromptでも異なる`cache_salt`によりcache hitが発生しないことを期待する。
- `isolated_namespace_warm` では、分離したnamespace内で2回目にcache hitが発生し、性能上の利点を維持できることを期待する。

## 対策編で使う表現

ローカルvLLM共有サーバでPrefix Cacheを有効にする場合、`cache_salt`をuser / project / workspaceなどの運用単位から安定生成し、cache namespaceとして扱う。共有してよい単位では同じsaltを使い、分けたい単位では異なるsaltを使うことで、Prefix Cacheの高速化と再利用範囲の制御を両立できる。
