import {T, useTr} from "../../i18n"
import {Equation} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const Sequence = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Text, speech and sensor measurements are sequences whose length is not fixed. A recurrent network reads one element at a time and summarises the past in a hidden state of constant size. The same parameters are used at every step.
            </p>} ko={<p>
                텍스트, 음성, 센서 측정값은 길이가 정해지지 않은 sequence이다. Recurrent network는 원소를 하나씩 읽고 과거의 정보를 일정한 크기의 hidden state에 담는다. 모든 step에서 같은 파라미터를 쓴다.
            </p>}/>

            <h2>{t("Language Modelling", "Language modeling")}</h2>
            <Equation x="p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}), \qquad p(x_t \mid x_{<t}) \approx p_\theta(x_t \mid h_{t-1})" terms={[
                ["x_t", t("character at step t", "step t의 글자")],
                ["T", t("length of the sequence", "sequence의 길이")],
                ["h_{t-1}", t("hidden state after the first t − 1 characters", "처음 t − 1개 글자를 읽은 뒤의 hidden state")],
                ["p_\\theta", t("distribution predicted by the network", "network가 예측한 분포")],
            ]}/>
            <T en={<p>
                Both pages train a character-level language model on the same corpus. The gradient of the loss with respect to earlier hidden states explains why the plain RNN learns long dependencies poorly and how the cell state of the LSTM reduces this problem.
            </p>} ko={<p>
                두 페이지 모두 같은 corpus로 글자 단위 language model을 학습한다. 앞선 hidden state에 대한 loss의 gradient를 보면 RNN이 long-term dependency를 잘 배우지 못하는 이유와 LSTM의 cell state가 이 문제를 줄이는 방식을 알 수 있다.
            </p>}/>

            <PageTable section="sequence" questions={{
                "rnn": {en: "How is a sequence summarised in a hidden state, and why does the gradient vanish?", ko: "Sequence를 hidden state에 어떻게 담으며, gradient는 왜 사라지는가?"},
                "lstm": {en: "How do the cell state and the gates preserve the gradient?", ko: "Cell state와 gate는 gradient를 어떻게 유지하는가?"},
            }}/>
        </>
    )
}

export default Sequence
