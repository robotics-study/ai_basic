import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const Language = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A large language model is a transformer trained to predict the next token of a large text corpus. The architecture differs from the original transformer in a few components, and most of the change in performance comes from the number of parameters and the amount of data.
            </p>} ko={<p>
                Large language model은 큰 text corpus에서 다음 token을 예측하도록 학습한 transformer이다. 구조는 원래의 transformer와 몇 가지 구성 요소가 다르며, 성능 차이는 대부분 파라미터 수와 데이터 양에서 온다.
            </p>}/>

            <h2>{t("Sequence Probability and Next-Token Prediction", "Sequence의 확률과 다음 token 예측")}</h2>
            <T en={<p>
                A language model is a probability distribution over token sequences. The chain rule expresses it by conditional distributions of a single
                token, so a function that maps a prefix to the distribution of the next token is sufficient:
            </p>} ko={<p>
                Language model은 token sequence에 대한 확률분포이다. Chain rule을 쓰면 이 분포는 token 하나의 조건부 분포로 나타난다. 따라서 앞부분을 받아 다음 token의 분포를 출력하는
                함수로 충분하다.
            </p>}/>
            <Equation x="p_\theta(w_1, \dots, w_T) = \prod_{t=1}^{T} p_\theta(w_t \mid w_1, \dots, w_{t-1}), \qquad \min_\theta \; -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(w_t \mid w_1, \dots, w_{t-1})" terms={[
                ["w_t", t("token t of the training text", "학습 텍스트의 t번째 token")],
                ["T", t("number of tokens", "token의 수")],
                ["p_\\theta", t("distribution over the vocabulary predicted by the model", "모델이 예측한 vocabulary의 확률 분포")],
                ["\\theta", t("parameters of the model", "모델의 파라미터")],
            ]}/>
            <T en={<p>
                The second expression is the maximum-likelihood objective. The text is its own label, so any text can be used for training without
                annotation. For example, if a model assigns the probabilities 0.5, 0.25 and 0.5 to the three tokens of a text, the sequence has the
                probability 0.0625 and the loss is <M x="-\tfrac13 \log 0.0625 = 0.924"/> nats per token. The RNN, the LSTM and the transformer of
                the preceding sections were trained with the same objective on characters.
            </p>} ko={<p>
                둘째 식은 maximum likelihood 목적 함수이다. 글 자체가 label이므로 annotation 없이 모든 글을 학습에 쓸 수 있다. 예를 들어 모델이 어떤 글의 세 token에 확률 0.5, 0.25, 0.5를
                부여하면 sequence의 확률은 0.0625이고 loss는 token당 <M x="-\tfrac13 \log 0.0625 = 0.924"/> nat이다. 앞 절의 RNN, LSTM, transformer도 글자 단위로 같은 목적 함수를
                써서 학습했다.
            </p>}/>

            <h2>{t("Stages of a Language Model", "Language model을 만드는 단계")}</h2>
            <T en={<p>
                The pages follow the order in which a model is built. Each stage has a different objective and different data:
            </p>} ko={<p>
                페이지들은 모델을 만드는 순서를 따른다. 단계마다 목적과 데이터가 다르다.
            </p>}/>
            <table>
                <thead><tr><th>{t("Stage", "단계")}</th><th>{t("Input", "입력")}</th><th>{t("Result", "결과")}</th></tr></thead>
                <tbody>
                    <tr><th>Tokenization</th><td>{t("text", "글")}</td><td>{t("vocabulary of subwords", "subword vocabulary")}</td></tr>
                    <tr><th>Pretraining</th><td>{t("large text corpus", "대규모 text corpus")}</td><td>{t("model that continues text", "글을 이어 쓰는 모델")}</td></tr>
                    <tr><th>Post-training</th><td>{t("instructions with answers, comparisons of answers", "instruction과 답, 답의 비교")}</td><td>{t("model that follows instructions", "instruction을 따르는 모델")}</td></tr>
                    <tr><th>Quantization</th><td>{t("trained weights", "학습된 weight")}</td><td>{t("smaller weights for inference", "inference에 쓰는 작은 weight")}</td></tr>
                    <tr><th>Decoding</th><td>prompt</td><td>{t("generated tokens", "생성한 token")}</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Scaling laws describe how the pretraining loss depends on the number of parameters and tokens, and they determine how a given amount of
                computation should be divided between the two. A small pretrained model with the components of current large models runs in the browser. The second page adapts this model to a task, and the third examines what additional computation at inference achieves.
            </p>} ko={<p>
                Scaling law는 pretraining loss가 파라미터 수와 token 수에 따라 어떻게 달라지는지를 나타내며, 주어진 계산량을 둘에 어떻게 나눌지를 정한다. 현재의 큰 모델과 같은 구성 요소를 갖춘 작은
                pretrained 모델을 브라우저에서 실행한다. 둘째 페이지에서는 이 모델을 하나의 task에 맞추고, 셋째 페이지에서는 inference에서 계산을 더 쓸 때 얻는 효과를 분석한다.
            </p>}/>

            <PageTable section="language" questions={{
                "llm": {en: "Which components and training stages turn a transformer into a large language model?", ko: "Transformer가 large language model이 되기까지 어떤 구성 요소와 학습 단계를 거치는가?"},
                "instruction-tuning": {en: "How does a pretrained model learn to answer requests, and why is a low-rank update sufficient?", ko: "Pretrained 모델은 요청에 답하는 것을 어떻게 배우며, 왜 low-rank update로 충분한가?"},
                "reasoning": {en: "What do intermediate steps and repeated sampling add after training?", ko: "학습이 끝난 뒤 중간 단계와 반복 sampling은 무엇을 더하는가?"},
            }}/>
        </>
    )
}

export default Language
