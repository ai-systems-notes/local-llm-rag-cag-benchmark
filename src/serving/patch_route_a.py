"""Route A: scheduler.py の「未検証ガード」assert を除去して CPU(external) KV 復元を通す試み。

結果（記事参照）: クラッシュは消えるが engine がデッドロックし、外部復元は 1 トークンも成立しない
（external_kv_transfer=0）。assert は無意味なガードではなく、align の外部トークン処理パスが
実装途中であることを隠していただけ、と分かる。

前提・注意:
  - vLLM 0.21.1rc1.dev243+ga5bbd81e2（vllm/vllm-openai:nightly）の行構成で確認。
    別バージョンでは対象文字列が変わり `assert ... not found` で止まる（安全側に倒すための guard）。
  - コンテナ内のインストール済み vLLM に直接当てる（検証目的）。実行後に vLLM を再起動する。
    例: docker exec vllm-server python /path/to/patch_route_a.py
"""
import pathlib

V = "/usr/local/lib/python3.12/dist-packages/vllm"
p = pathlib.Path(V + "/v1/core/sched/scheduler.py")
s = p.read_text()
old = (
    '        assert num_external_computed_tokens == 0, (\n'
    '            "External KV connector is not verified yet"\n'
    '        )\n'
)
new = (
    '        # [ROUTE A PATCH] removed guard to allow external(CPU) KV restore\n'
    '        # was: assert num_external_computed_tokens == 0\n'
)
assert old in s, "RouteA: assert block not found (source changed?)"
p.write_text(s.replace(old, new))
print("ROUTE A applied: scheduler.py assert removed")
