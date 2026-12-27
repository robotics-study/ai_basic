import {T, useTr} from "../../i18n"
import {Equation} from "../../ui/math"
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

            <h2>{t("Training Objective", "학습 목적함수")}</h2>
            <Equation x="\min_\theta \; -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(w_t \mid w_1, \dots, w_{t-1})" terms={[
                ["w_t", t("token t of the training text", "학습 텍스트의 t번째 token")],
                ["T", t("number of tokens", "token의 수")],
                ["p_\\theta", t("distribution over the vocabulary predicted by the model", "모델이 예측한 vocabulary의 확률 분포")],
                ["\\theta", t("parameters of the model", "모델의 파라미터")],
            ]}/>
            <T en={<p>
                The page follows the order in which a model is built: tokenization, architecture, pretraining and scaling laws, decoding, quantization and post-training. A small pretrained model with the same components runs in the browser.
            </p>} ko={<p>
                페이지는 모델을 만드는 순서대로 tokenization, 구조, pretraining과 scaling law, decoding, quantization, post-training을 다룬다. 같은 구성 요소를 갖춘 작은 pretrained 모델을 브라우저에서 실행한다.
            </p>}/>

            <PageTable section="language" questions={{
                "llm": {en: "Which components and training stages turn a transformer into a large language model?", ko: "Transformer가 large language model이 되기까지 어떤 구성 요소와 학습 단계를 거치는가?"},
            }}/>
        </>
    )
}

export default Language
