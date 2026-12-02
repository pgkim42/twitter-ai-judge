# Twitter AI Judge

영어 트윗의 본문만 보고 `AI 생성 의심` 배지를 붙일 만한지 실험하는 프로젝트다. 처음엔 모든 글을 AI와 사람 중 하나로 분류했다. 이제는 점수가 기준을 넘긴 글에만 배지를 붙이기로 했다. 배지가 없다고 사람이 썼다고 볼 수는 없다.

지금까지 구현한 범위는 Jev 평가와 로컬 분류기의 학습·평가까지다. 크롬 확장과 배지 UI는 아직 만들지 않았다. 실제 X 피드에서 트윗을 직접 수집한 적도 없다.

## 데이터

| 데이터셋 | 실험에서 쓴 범위 |
| --- | --- |
| [Unmasking the Imposters](https://huggingface.co/datasets/redasers/Unmasking-the-Imposters) | `gpt4o`의 영어 트윗으로 첫 평가와 로컬 분류기 학습을 진행했다. 라벨은 `0`이 사람, `1`이 AI 생성이다. 학습에서 평가 분할과 본문이 겹친 2건을 제외했다. |
| [Sentiment140](https://huggingface.co/datasets/stanfordnlp/sentiment140) | 서로 다른 작성자의 2009년 영어 트윗으로 오탐을 검사했다. 현대 LLM이 나오기 전의 글이라 오탐 검사에 쓸 수 있지만, 최신 X를 대표하지 않고 AI 탐지율도 잴 수 없다. |
| [AuTexTification](https://huggingface.co/datasets/symanto/autextification2023) | 추가 학습에 영어 트윗만 사용했다. 사람 글과 BLOOM·GPT-3 계열 모델이 만든 글을 포함한다. 라이선스는 CC BY-NC-SA 4.0이다. |

[Unmasking 논문](https://aclanthology.org/2025.coling-main.607/)에 따르면 연구진은 GPT-4o에 사람 트윗을 주고 같은 감정을 살리되 표현과 문장 구조를 바꾸게 했다. 노골적인 챗봇 안내 문구는 후처리에서 뺐다. 이 실험은 작성 경위를 아는 표본을 비교한 결과이지, 현재 X 피드의 전체 정확도를 잰 결과는 아니다.

## Jev를 먼저 써 본 결과

[`evaluate-jev.mjs`](evaluate-jev.mjs)는 라벨을 빼고 본문만 Jev `Choice`에 보낸다. 라벨은 로컬에서 채점에만 쓴다. 초기 세 조건은 동일한 validation 트윗 100건(사람 글 50건, AI 글 50건)에서 비교했다. 모델은 `jev-1.14.0`이었다.

| 조건 | AI 글 탐지 | 사람 글 오탐 | 판단 보류 |
| --- | ---: | ---: | ---: |
| [사람 / AI / 보류](validation-100.json) | 0/50 | 0/50 | 98/100 |
| [사람 / AI로만 판정](validation-100-binary.json) | 9/50 (18%) | 1/50 (2%) | 0 |
| [선택지는 유지하고 지시문만 변경](validation-100-binary-balanced.json) | 8/50 (16%) | 0/50 | 0 |

이진 판정에서 놓친 AI 글 41건은 모두 이전 조건에서 보류한 글이었다. 지시문을 바꿔도 41건 중 새로 잡은 글은 없었다. 이후에는 [Jev `probabilities.ai`](https://docs.typesafe.ai/primitives/choice)를 `aiScore`로 저장하고, Jev가 고른 답을 바로 판정에 쓰지 않고 점수 기준을 따로 정했다.

## 로컬 분류기와 배지 기준

[`compare_classifiers.py`](compare_classifiers.py)는 문자 3~5개 조각을 TF-IDF로 변환하고 로지스틱 회귀를 학습한다. Jev와 로컬 분류기 모두 validation에서 오탐률 2% 이내로 기준을 정했다. 별도 test에서는 기준을 바꾸지 않았다.

| 같은 GPT-4o test 100건 | AI 글 탐지 | 사람 글 오탐 |
| --- | ---: | ---: |
| Jev | 7/50 (14%) | 3/50 (6%) |
| 로컬 분류기 | 32/50 (64%) | 2/50 (4%) |

[비교 결과 JSON](classifier-comparison-100.json)에는 두 모델의 점수와 기준이 들어 있다. test 오탐률은 둘 다 validation에서 정한 2%를 넘었다.

로컬 분류기의 기준을 validation 오탐 0건으로 더 엄격하게 정해도 [GPT-4o 전체 test](badge-zero-fpr-full.json)에서는 AI 글 189/443건을 잡았지만 사람 글 11/443건에도 잘못 배지를 붙였다. 이 기준을 고정하고 [Sentiment140 1,000건](sentiment140-badge-1000.json)에 적용했을 때는 사람 글 7건(0.7%)을 잘못 표시했다.

## 6,000건을 추가로 학습한 결과

원래 학습 표본 7,086건에 Sentiment140 사람 글 1,500건과 AuTexTification 사람 글 1,500건·AI 글 3,000건을 더했다. Sentiment140은 학습·보정·평가에 쓰인 작성자와 본문이 서로 겹치지 않게 나눴다. 기존 모델에도 같은 새 보정 자료를 써서 기준 변경과 추가 학습의 효과를 나눠 봤다. 두 모델 모두 GPT-4o validation과 별도 Sentiment140 1,000건에서 사람 글 오탐이 0건인 기준을 골랐다.

| 평가 | 기존 학습·기존 기준 | 기존 학습·새 기준 | 추가 학습·새 기준 |
| --- | ---: | ---: | ---: |
| 기존 Sentiment140 오탐 | 7/1,000 | 0/1,000 | 1/1,000 |
| 새 작성자 Sentiment140 오탐 | 3/1,000 | 0/1,000 | 0/1,000 |
| GPT-4o test 사람 글 오탐 | 11/443 | 1/443 | 1/443 |
| GPT-4o test AI 글 탐지 | 189/443 (42.7%) | 42/443 (9.5%) | 63/443 (14.2%) |

오탐 감소는 주로 기준을 엄격하게 바꾼 효과였다. 추가 학습 모델은 같은 보정 절차에서 GPT-4o test 오탐을 1건으로 유지하면서 AI 글을 21건 더 잡았다. 기존 Sentiment140에서는 기준만 바꾼 모델의 오탐이 한 건 더 적었다. [재학습 결과](badge-augmented-evaluation.json)에서 표본별 집계를 확인할 수 있다.

### 남은 오탐

분류기는 `feeling`이나 `absolutely` 안의 서로 겹치는 문자 조각을 여러 AI 신호로 계산했다. 재학습한 뒤에도 남은 Sentiment140 오탐 한 건(368862번 행)에서는 `Unfortunately`가 대표적이었다. 추가 학습을 포함한 전체 학습 표본에서 이 단어는 사람 글 7건, AI 글 29건에 나왔다. 원문 점수는 0.8984였다. `Unfortunately,`만 빼서 다시 계산하자 0.8285로 내려가 배지 기준 0.8715를 넘지 않았다. 점수 차이는 모델이 이 표현을 과하게 반영했다는 뜻이다. 표현 자체가 AI 작성의 근거가 되지는 않는다.

## 실행 방법

Node.js 24 이상과 `uv`가 필요하다. Jev를 다시 호출할 때만 [TypeSafe 키](https://console.typesafe.ai/keys)가 필요하다. 키는 `TYPESAFE_API_KEY` 환경변수나 Git에서 제외한 `.env.local`로 전달한다. 아래 명령은 `.env.local`에 키를 따로 설정한 경우를 기준으로 한다.

```bash
# validation/test 각각 100건. 호출마다 공개 연구 데이터의 본문을 TypeSafe로 보낸다.
node --env-file=.env.local evaluate-jev.mjs --binary --binary-prompt balanced --split validation --per-class 50 > run-validation.json
node --env-file=.env.local evaluate-jev.mjs --binary --binary-prompt balanced --split test --per-class 50 > run-test.json

# 저장된 Jev 점수로 두 모델 비교. 이 단계부터 Jev를 다시 호출하지 않는다.
uv run --python 3.13 --script compare_classifiers.py validation-100-jev-scores.json test-100-jev-scores.json --max-fpr 0.02

# 추가 데이터로 다시 학습하고 비교한다. ZIP은 Stanford 배포본을 사용한다.
curl -fL https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip -o sentiment140.zip
uv run --python 3.13 --script evaluate_augmented.py sentiment140.zip

# 회귀 테스트
node --test evaluate-jev.test.mjs
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest test_compare_classifiers test_evaluate_augmented
```

## 데모와 실제 배포

데모에서는 높은 점수를 받은 글에만 `AI 생성 의심` 배지를 붙인다. 나머지 글은 그대로 둔다. 툴팁에는 본문 패턴을 보고 내린 추정이며 작성 이력을 확인하지 않았다고 적는다. 실제 연동 전에 다른 출처의 사람 글과 학습에 없던 모델의 글에서 오탐과 탐지율을 다시 재야 한다. Sentiment140에서 0/1,000건이라는 결과를 얻어도 실제 피드에서 오탐이 없다고 보장하지 않는다.

[X 이용약관](https://x.com/en/tos)은 사전 서면 허가 없는 크롤링·스크래핑을 원칙적으로 금지한다. 자동으로 읽는 확장이 브라우저 안에서만 작동해도 허용 여부를 단정할 수 없다. 실제 연동을 검토할 때는 [X 개발자 정책](https://docs.x.com/developer-terms/policy), 데이터셋 이용 조건, [개인정보 처리 기준](https://pipc.go.kr/np/cop/bbs/selectBoardArticle.do?bbsId=BS074&mCode=C020010000&nttId=10362)을 따로 확인한다. 첫 포트폴리오 데모는 직접 썼거나 사용 허락을 받은 예시 글을 넣은 모의 타임라인으로 만든다.
