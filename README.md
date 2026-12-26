# clariftiming-lab

Mô hình exact (phân số `Fraction`, không Monte Carlo, thư viện chuẩn
thuần) về câu hỏi: **agent nên hỏi câu làm rõ trước khi search, hay
search một lúc rồi mới hỏi — và đáp án đổi chiều ở đâu?**

Lấy cảm hứng từ abstract của *Clarification Timing under a Fixed
Search Budget* (Zhimei Chen, Mu Chen, arXiv:2612.41080, nộp
24/12/2026). Lab này chỉ đọc abstract, **không tái lập** thí nghiệm
của tác giả (khẳng định của tác giả: giao thức Onset trượt một câu
hỏi yes/no dọc ngân sách search cố định trên 792 câu hỏi mơ hồ thật;
với 4 search, hỏi trước nâng success từ 0,283 lên 0,446, hỏi sau 3
search mất 0,016 toàn bộ do mất evidence; ở 8 search với prior đều
thiệt hại không còn phát hiện được và đảo ngược ở nhóm từ 4 reading
trở lên). Mọi số dưới đây là của mô hình tự hình thức hoá trong repo
này.

## Mô hình

- `R` reading của một yêu cầu mơ hồ; intent ẩn là reading `j` với
  prior `prior[j]`. Reading `i` có bằng chứng truy xuất được với xác
  suất `exist[i]`; mỗi search nhắm vào `i` tìm thấy bằng chứng với
  xác suất `hazard[i]` nếu bằng chứng tồn tại và chưa tìm thấy.
  Search hụt cập nhật hậu nghiệm "bằng chứng có tồn tại không".
- Ngân sách `B` search và một câu hỏi làm rõ: yes/no về một tập con
  reading (`partition`), về một reading (`singleton`), hoặc câu hỏi
  mở lộ intent (`open`). Đáp án sai với xác suất `eps`; hỏi có thể tốn
  search (`cost`).
- Success = lựa chọn cuối đúng intent **và** bằng chứng của intent đã
  tìm thấy. Chính sách: DP tối ưu thích ứng (search/hỏi/dừng theo
  trạng thái), `timing(t)` = `t` search tham lam rồi hỏi câu tốt nhất
  cho trạng thái đã tới rồi search tối ưu DP, `never` = không hỏi,
  `greedy` = phân bổ search tham lam không hỏi. Mọi giá trị exact
  bằng `Fraction` trên trạng thái (hậu nghiệm intent, mặt nạ bằng
  chứng đã tìm, số lần hụt từng reading, search còn lại, đã hỏi chưa).

## Phát hiện chính (benchmark 10 bảng, ~70 giây)

- **Bằng chứng chắc chắn tồn tại thì hỏi trước luôn tối ưu, hỏi muộn
  mất tuyến tính**: `a=1, h=1/2, B=4`, success theo vị trí hỏi
  `t=0..4` là R=4: 0,4688 → 0,4531 → 0,4375 → 0,4219 → 0,4062;
  R=2: 0,9375 → 0,8125. Search không nói gì về intent (xác suất tìm
  thấy bằng nhau dưới mọi intent khi bằng chứng độc lập với intent),
  nên khám phá trước chỉ đốt search vào reading sai. DP thích ứng
  bằng đúng `timing(0)`.
- **Đảo ngược xuất hiện khi bằng chứng có thể không tồn tại**: `a=1/2,
  h=1` (một lần kiểm tra lộ tồn tại), R=4 B=4: t=0 cho 0,3750 nhưng
  t=2 cho **0,4062**; R=3: 0,4167 → 0,4583 ngay từ t=1. Khám phá
  trước không cho biết intent, nhưng cho biết reading nào *có bằng
  chứng*, và câu hỏi sau đó nhắm vào đúng các reading đó thay vì
  chia mù. R=2 mọi vị trí bằng nhau (0,5000); R=6 B=4 hỏi trước lại
  thắng (0,2917, t≥3 tụt) — ngân sách quá nhỏ để kiểm tra đủ nhiều
  reading. Vùng đảo ngược là một cửa sổ theo R, không đơn điệu.
- **Ngưỡng hazard: search hụt phải đủ thông tin về tồn tại**. R=4
  B=6 a=1/2: h=1/4 và h=1/2 hỏi trước tối ưu (0,2473 / 0,3418, giảm
  dần theo t); h=3/4 đảo ngược (t=0: 0,3711, t=2: **0,3826**); h=1
  đảo ngược mạnh hơn. Hụt mà không loại trừ được tồn tại thì khám phá
  trước vẫn là đốt ngân sách.
- **Trần intent của một câu yes/no là 2/R, và toàn bộ chênh lệch
  timing nằm ở bằng chứng**: phân rã R=4 cho P(lựa chọn = intent) =
  0,5000 ở mọi t trong cả hai chế độ; success = P(bằng chứng của
  intent được tìm thấy) cho tới khi hỏi quá muộn (t=3,4: bằng chứng
  0,4375/0,5000 nhưng success kẹt 0,4062 — bằng chứng tìm thấy cho
  reading mà câu hỏi không còn phân biệt được). Đây là cơ chế "mất
  evidence" của abstract, tách exact.
- **Dạng câu hỏi chỉ quan trọng khi hỏi sớm**: R=4 a=1/2 h=1, hỏi ở
  t=0: partition 0,3750 thắng singleton 0,3438, nhưng tối ưu thích
  ứng của hai dạng bằng nhau (0,4062) vì sau khám phá, hỏi về một
  reading đã có bằng chứng là đủ. Câu hỏi mở hỏi-trước thắng tuyệt
  đối khi a=1 (0,9375) nhưng khi a=1/2 mọi vị trí bằng nhau (0,5000
  = trần tồn tại).
- **Chi phí câu hỏi xoá lợi ích hỏi muộn trước tiên**: R=4 B=4
  a=1/2 h=1, cost=1 làm t=0/1/2 bằng nhau (0,3750), cost=2 hỏi
  trước thắng rõ (0,3750 so 0,2500 ở t=2). Nhiễu đáp án eps bào mòn
  đều: eps=1/4 tối ưu còn 0,3203, eps=1/2 câu hỏi vô giá trị exact
  (bằng `never` 0,2344) — nhưng thứ tự timing không đổi.
- **Prior lệch thu hẹp cả hai phía**: top=3/4 thì `never` đã 0,4115
  và lợi ích hỏi muộn chỉ còn 0,4583 → 0,4688; prior đều cho khoảng
  đảo ngược rộng nhất. Tương quan intent–bằng chứng (bằng chứng của
  reading đúng dễ tồn tại hơn) nhân success lên gần tỉ lệ
  (exist_self 1/4→1: tối ưu 0,2448 → 0,9792 ở R=3) nhưng không đổi
  vị trí hỏi tối ưu — search lúc này *có* nói về intent, vậy mà hỏi
  muộn vẫn thắng vì lý do tồn tại, không phải lý do intent.
- **Census**: 64 ô chế độ (R∈{3,4}, a,h ∈ {1/4,1/2,3/4,1}, prior
  đều/lệch, B=4): hỏi trước tốt nhất duy nhất 46 ô, hỏi muộn thắng
  nghiêm ngặt 18 ô, không hỏi không bao giờ thắng câu hỏi miễn phí.
  Phân bổ search tham lam theo lợi ích biên thua DP ở 201/1.458 ô
  dị thể (khoảng cách tệ nhất 0,0371: tham lam rải search sang
  reading dự phòng thay vì dồn cho reading MAP, vì mục tiêu là max
  chứ không phải tổng). DP thích ứng thắng timing cố định tốt nhất ở
  21/216 ô dị thể (tệ nhất 0,0052): giao thức trượt-câu-hỏi cố định
  bỏ lại một ít giá trị so với quyết định hỏi theo trạng thái.

## Chạy

```bash
python3 -m unittest discover -s tests   # 15 test
python3 benchmarks/run.py               # 10 bảng, ~70 giây
```

## English summary

Exact `Fraction` model of when to ask a clarifying question under a
fixed search budget, inspired by the abstract of arXiv:2612.41080
(this lab does not reproduce the authors' experiment). If evidence
certainly exists, asking first is optimal and delay loses linearly —
search says nothing about intent. If evidence may not exist and a
miss is informative about existence, exploring first reverses the
ranking: the question can then target readings that actually have
evidence. The reversal is a window in the number of readings, needs
a hazard above a threshold, and is erased first by charging the
question against the budget. One yes/no question caps intent
accuracy at 2/R; all timing differences live in the evidence term.

## Giấy phép

MIT.
