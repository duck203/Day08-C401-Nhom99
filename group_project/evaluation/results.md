# RAG Evaluation Results

## Framework sử dụng

DeepEval fallback: local-compatible.

Pipeline ưu tiên DeepEval với 4 metrics. Nếu môi trường chưa có judge/API phù hợp, script tự fallback sang local-compatible metrics để demo vẫn chạy được.

## Overall Scores

| Metric | Score |
|--------|-------|
| faithfulness | 0.998 |
| answer_relevance | 0.534 |
| context_recall | 0.552 |
| context_precision | 0.699 |
| average | 0.696 |

## A/B Comparison

| Config | Faithfulness | Answer relevance | Context recall | Context precision | Average |
|--------|--------------|------------------|----------------|-------------------|---------|
| hybrid_rerank | 1.0 | 0.699 | 0.552 | 0.699 | 0.738 |
| hybrid_without_rerank | 1.0 | 0.719 | 0.543 | 0.719 | 0.745 |

## Worst Performers

- RAG pipeline cần làm gì nếu hybrid search có score thấp? | recall=0.188
- Luật Phòng chống ma túy 2021 quy định các hình thức cai nghiện nào? | recall=0.214
- Bài viết về quản lý nghệ sĩ khuyến nghị gì? | recall=0.409

## Recommendations

- Bổ sung thêm câu hỏi định lượng theo từng điều/khoản và phụ lục chất ma túy.
- Bật Jina reranker khi mạng ổn định để cải thiện thứ tự evidence.
- Chạy DeepEval với judge API thật trước buổi demo để có điểm đánh giá chuẩn hơn.
