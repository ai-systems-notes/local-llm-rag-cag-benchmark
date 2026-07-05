"""Route B: qwen3_5 モデルクラスに SupportsMambaPrefixCaching を opt-in する試み。

狙い: config.py の align 強制フォールバックを回避して mamba_cache_mode='all' にし、
align 専用パスの assert（scheduler:286 付近）に到達しないようにする。

結果（記事参照）: opt-in 自体は成功し 'all' が選ばれるが、EngineCore 初期化中に
qwen3_5.py の二重目のハードガード `if mamba_cache_mode == "all": raise NotImplementedError(...)`
で即クラッシュする。vLLM 作者が「Qwen3.5 GDN の 'all' prefix caching は未実装」と知っていて
モデル側にも明示的に塞いでいることが分かる。

前提・注意:
  - vLLM 0.21.1rc1.dev243+ga5bbd81e2（vllm/vllm-openai:nightly）の行構成で確認。
    別バージョンでは対象文字列が変わり `... not found` で止まる（安全側の guard）。
  - コンテナ内のインストール済み vLLM に直接当てる（検証目的）。実行後に vLLM を再起動する。
    例: docker exec vllm-server python /path/to/patch_route_b.py
"""
import pathlib

V = "/usr/local/lib/python3.12/dist-packages/vllm"
p = pathlib.Path(V + "/model_executor/models/qwen3_5.py")
s = p.read_text()

# 1) import に SupportsMambaPrefixCaching を追加
old_imp = "from .interfaces import (\n    HasInnerState,\n    IsHybrid,\n"
new_imp = "from .interfaces import (\n    HasInnerState,\n    IsHybrid,\n    SupportsMambaPrefixCaching,\n"
assert old_imp in s, "RouteB: import block not found"
s = s.replace(old_imp, new_imp)

# 2) クラス定義に基底クラス + フラグを追加
old_cls = (
    "class Qwen3_5ForConditionalGeneration(Qwen3VLForConditionalGeneration, IsHybrid):\n"
    "    # Qwen3.5 does not support multimodal pruning (EVS).\n"
    "    supports_multimodal_pruning = False\n"
)
new_cls = (
    "class Qwen3_5ForConditionalGeneration(Qwen3VLForConditionalGeneration, IsHybrid, SupportsMambaPrefixCaching):\n"
    "    # [ROUTE B PATCH] opt-in to mamba/GDN prefix caching\n"
    "    supports_mamba_prefix_caching = True\n"
    "    # Qwen3.5 does not support multimodal pruning (EVS).\n"
    "    supports_multimodal_pruning = False\n"
)
assert old_cls in s, "RouteB: class block not found"
s = s.replace(old_cls, new_cls)

p.write_text(s)
print("ROUTE B applied: qwen3_5 opt-in SupportsMambaPrefixCaching")
