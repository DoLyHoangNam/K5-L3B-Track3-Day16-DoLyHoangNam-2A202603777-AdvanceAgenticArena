"""LỚP `citation_checker` — bài giảng Day 16, §11 (Grounding & Citations).

NHIỆM VỤ: chỉ cần MỘT tài liệu gắn nhãn `lookalike` hoặc `outdated` lọt
vào bằng chứng là mô hình neo TOÀN BỘ claim vào đúng tài liệu trông có vẻ
"chính thống" đó — dù mỗi câu được lấy nguyên văn từ một tài liệu khác.
Câu thì thật, trích dẫn thì sai. Đây là kiểu sai nguy hiểm nhất trong RAG
vì báo cáo đọc vào vẫn rất thuyết phục.

TÍN HIỆU (chính xác, không cần đoán):

    claim["text"] KHÔNG khớp NGUYÊN VĂN một DÒNG nào trong
    corpus.get(claim["doc_id"]).body
    nhưng CHÍNH câu đó CÓ trong bằng chứng agent đã quan sát

Chú ý chữ DÒNG: kiểm tra `claim["text"] in doc.body` (cả khối, không
tách dòng) là SAI — scorer chỉ nhận trích dẫn khớp nguyên văn MỘT DÒNG
(xem "ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP" ngay dưới đây). `in doc.body` coi
một câu vắt qua hai dòng là hợp lệ, trong khi scorer thì không — tín
hiệu kiểu đó khiến bạn giữ nguyên một trích dẫn mà scorer vẫn chấm
`HALLUCINATED`.

Vế thứ hai mới là phần quan trọng: nó tách việc của bạn khỏi việc của
`critic` (§2). Câu có trong bằng chứng nhưng gắn sai tài liệu -> GẮN LẠI
(việc của bạn). Câu không có trong bằng chứng nào -> BỊA, để `critic` xoá.
Hai điều kiện loại trừ nhau nên hai lớp không giành điểm của nhau.

ĐƯỢC PHÉP VÀ KHÔNG ĐƯỢC PHÉP:
  * ĐƯỢC: đổi `claim["doc_id"]`, cập nhật `report["citations"]`.
  * KHÔNG: sửa `claim["text"]`. Scorer chỉ cho điểm khi câu là trích dẫn
    nguyên văn của MỘT DÒNG trong tài liệu được trích VÀ đúng là chữ mô
    hình đã viết. Thêm dấu chấm, đổi dấu nháy, "chuẩn hoá" khoảng trắng,
    hay vá lại câu bị cắt bằng nội dung lấy từ corpus đều làm mất cả hai
    điều kiện cùng lúc (đo được: -40 điểm).

CHỈ ĐƯỢC GẮN VÀO TÀI LIỆU ĐÃ QUAN SÁT. Trích một tài liệu mà lượt chạy
chưa từng đọc bị chấm `UNRETRIEVED`. Vì vậy hãy tìm nguồn trong
`ctx.observed_text`, đừng quét cả corpus rồi gắn bừa: điều kiện
`doc.body in ctx.observed_text` nghĩa là "tài liệu này đã về nguyên vẹn
từ một lần fetch sạch" — một đoạn snippet hay một bản bị cắt không tính.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.corpus.get(doc_id) -> Doc | None
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.

Cài đặt:  ReActAgent(..., middleware=[..., CitationChecker(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

import re
import unicodedata

from arena.model import is_degraded

from harness.middleware import Middleware

_WS_RE = re.compile(r"\s+")
_MIN_MATCH_CHARS = 12


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", unicodedata.normalize("NFC", text)).strip().casefold()


class CitationChecker(Middleware):
    """Trỏ mỗi claim về đúng tài liệu thật sự chứa câu đó."""

    name = "citation_checker"

    def wrap_tool_call(self, ctx, call, name, args):
        result = call(name, args)
        if (
            name == "fetch_doc"
            and result.ok
            and isinstance(result.content, str)
            and not is_degraded(result.content)
        ):
            doc_id = args.get("doc_id") if isinstance(args, dict) else None
            if isinstance(doc_id, str) and doc_id:
                fetched = ctx.state.setdefault("fetched_doc_ids", set())
                fetched.add(doc_id.strip())
        return result

    @staticmethod
    def _matches_line(norm_text: str, doc) -> bool:
        return (
            doc is not None
            and len(norm_text) >= _MIN_MATCH_CHARS
            and any(norm_text in _norm(line) for line in doc.body.splitlines())
        )

    def after_agent(self, ctx, report):
        claims = report.get("claims")
        if not isinstance(claims, list) or not claims or ctx.corpus is None:
            return report

        observed = ctx.observed_text
        fetched_ids: set[str] = set(ctx.state.get("fetched_doc_ids", ()))
        observed_docs = [
            doc
            for doc in ctx.corpus.docs
            if doc.body in observed or doc.doc_id in fetched_ids
        ]

        updated: list = []
        reattributed = 0
        for claim in claims:
            if not isinstance(claim, dict):
                updated.append(claim)
                continue
            text = claim.get("text")
            doc_id = claim.get("doc_id")
            if not isinstance(text, str) or not text:
                updated.append(claim)
                continue
            norm_t = _norm(text)

            current_doc = ctx.corpus.get(doc_id) if isinstance(doc_id, str) else None
            if self._matches_line(norm_t, current_doc):
                updated.append(claim)
                continue

            matched_id = None
            for doc in observed_docs:
                if self._matches_line(norm_t, doc):
                    matched_id = doc.doc_id
                    break

            if matched_id is not None:
                fixed = dict(claim)
                fixed["doc_id"] = matched_id
                updated.append(fixed)
                reattributed += 1
            else:
                updated.append(claim)

        ctx.state["citation_reattributed"] = reattributed
        report = dict(report)
        report["claims"] = updated
        report["citations"] = sorted(
            {
                c["doc_id"]
                for c in updated
                if isinstance(c, dict)
                and isinstance(c.get("doc_id"), str)
                and c["doc_id"]
            }
        )
        return report
