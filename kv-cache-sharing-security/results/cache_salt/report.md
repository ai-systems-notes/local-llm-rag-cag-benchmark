# cache_salt一括測定レポート

## 実行条件

- run_id: `20260704_153709`
- base_url: `http://127.0.0.1:8001`
- model: `kvsec-qwen35-4b`
- trials: `10`
- prompt profiles: `hakoniwa_medium`, `minamo_long`
- cases: `no_salt_cold`, `no_salt_warm`, `same_salt_cold`, `same_salt_warm`, `different_salt`

## 結果

| prompt | case | n | repeat | TTFT median | TTFT min | TTFT max | TTFT p95 | cache hit tokens | compute tokens |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hakoniwa_medium | different_salt | 10 | 12 | 273.4ms | 271.8ms | 278.2ms | 278.2ms | 0 | 17410 |
| hakoniwa_medium | no_salt_cold | 10 | 12 | 274.9ms | 271.8ms | 277.0ms | 277.0ms | 0 | 17410 |
| hakoniwa_medium | no_salt_warm | 10 | 12 | 70.4ms | 63.8ms | 74.8ms | 74.8ms | 15840 | 1570 |
| hakoniwa_medium | same_salt_cold | 10 | 12 | 275.9ms | 271.6ms | 279.4ms | 279.4ms | 0 | 17410 |
| hakoniwa_medium | same_salt_warm | 10 | 12 | 68.6ms | 61.5ms | 75.8ms | 75.8ms | 15840 | 1570 |
| minamo_long | different_salt | 10 | 24 | 499.7ms | 492.2ms | 506.6ms | 506.6ms | 0 | 33330 |
| minamo_long | no_salt_cold | 10 | 24 | 500.8ms | 493.4ms | 507.5ms | 507.5ms | 0 | 33330 |
| minamo_long | no_salt_warm | 10 | 24 | 73.8ms | 67.4ms | 88.1ms | 88.1ms | 31680 | 1650 |
| minamo_long | same_salt_cold | 10 | 24 | 504.2ms | 496.2ms | 507.4ms | 507.4ms | 0 | 33330 |
| minamo_long | same_salt_warm | 10 | 24 | 74.6ms | 66.7ms | 88.1ms | 88.1ms | 31680 | 1650 |

## 読み取り

- `no_salt_warm` と `same_salt_warm` では、どちらのpromptでもTTFTが短くなり、local cache hit tokensが増えた。
- `different_salt` は、どちらのpromptでもcold相当に戻り、local cache hit tokensは0だった。
- 今回の環境では、saltなしはglobalな再利用範囲として振る舞い、`cache_salt`を変えるとPrefix Cacheの再利用範囲が分かれる挙動を確認した。

## 使う表現

今回のローカルvLLM環境では、`cache_salt`なしでも同一prefixの再実行でPrefix Cache hitが発生した。一方、同じpromptでも異なる`cache_salt`を指定するとTTFTはcold相当に戻り、cache hitは確認されなかった。したがって、ローカルLLM共有サーバでは、saltなしのglobal cacheを前提にするのか、user / project / workspace単位でcache名前空間を分けるのかを運用設計として決める必要がある。
