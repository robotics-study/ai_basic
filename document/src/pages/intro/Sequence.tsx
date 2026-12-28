import {T, useTr} from "../../i18n"
import {Equation, M} from "../../ui/math"
import PageTable from "../../ui/PageTable"

const Sequence = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Text, speech and sensor measurements are sequences whose length is not fixed. The first page treats models that read a fixed number of preceding words. A recurrent network removes this limit. It reads one element at a time and summarizes the past in a hidden state of constant size, using the same parameters at every step.
            </p>} ko={<p>
                텍스트, 음성, 센서 측정값은 길이가 정해지지 않은 sequence이다. 첫 페이지에서는 앞의 단어를 정해진 수만큼 읽는 모델을 다룬다. Recurrent network에는 이 제한이 없다. 원소를 하나씩 읽고 과거의 정보를 일정한 크기의 hidden state에 담으며, 모든 step에서 같은 파라미터를 쓴다.
            </p>}/>

            <h2>{t("Language Modeling", "Language modeling")}</h2>
            <Equation x="p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}), \qquad p(x_t \mid x_{<t}) \approx p_\theta(x_t \mid h_{t-1})" terms={[
                ["x_t", t("character at step t", "step t의 글자")],
                ["T", t("length of the sequence", "sequence의 길이")],
                ["h_{t-1}", t("hidden state after the first t − 1 characters", "처음 t − 1개 글자를 읽은 뒤의 hidden state")],
                ["p_\\theta", t("distribution predicted by the network", "network가 예측한 분포")],
            ]}/>
            <T en={<p>
                The equation on the left is the product rule of probability and holds for every distribution. The approximation on the right is the modeling assumption: the network
                replaces the whole prefix by the vector <M x="h_{t-1}"/>. Everything that later predictions need must therefore be contained in this
                vector. The model is trained by minimizing the cross-entropy, the mean of <M x="-\log p_\theta(x_t \mid h_{t-1})"/> over
                the characters of a corpus, in nats per character. A model that assigns equal probability to 34 characters has a loss of{" "}
                <M x="\log 34 = 3.53"/>.
            </p>} ko={<p>
                왼쪽 식은 확률의 곱셈 정리이며 모든 분포에서 성립한다. 오른쪽 근사는 모델의 가정이다. 신경망은 앞부분 전체를 벡터{" "}
                <M x="h_{t-1}"/>로 대체한다. 따라서 이후의 예측에 필요한 모든 정보가 이 벡터에 들어 있어야 한다. 모델은 cross-entropy, 즉 corpus의
                글자에 대한 <M x="-\log p_\theta(x_t \mid h_{t-1})"/>의 평균을 최소화하도록 학습하며, 단위는 글자당 nat이다. 글자 34개에 같은
                확률을 부여하는 모델의 loss는 <M x="\log 34 = 3.53"/>이다.
            </p>}/>

            <h2>{t("Long-Term Dependencies", "Long-term dependency")}</h2>
            <T en={<p>
                In a text, the correct continuation can depend on a name that occurred many sentences earlier. The state must then retain the
                name over all intermediate steps, and training must connect the prediction with the step at which the name was read. The second requirement is
                the difficult one. The gradient passes through one Jacobian per step, and the product of many Jacobians usually tends to 0 or grows without bound.
            </p>} ko={<p>
                글의 다음 부분이 여러 문장 앞에 나온 이름에 의존할 수 있다. 이 경우 상태는 중간의 모든 step 동안 이름을 유지해야 하고, 학습은 예측을
                이름을 읽은 step과 연결해야 한다. 어려운 것은 두 번째 조건이다. Gradient는 step마다 Jacobian을 하나씩 거치며, 많은 Jacobian의 곱은 대개 0에
                가까워지거나 한없이 커진다.
            </p>}/>
            <table>
                <thead><tr><th></th><th>RNN</th><th>LSTM</th></tr></thead>
                <tbody>
                    <tr><th>{t("state", "상태")}</th><td>{t("hidden state", "hidden state")}</td><td>{t("hidden state and cell state", "hidden state와 cell state")}</td></tr>
                    <tr><th>{t("update of the state", "상태의 갱신")}</th><td>{t("matrix product and tanh", "행렬곱과 tanh")}</td><td>{t("addition, scaled by gates", "gate를 곱한 덧셈")}</td></tr>
                    <tr><th>{t("factor of the gradient per step", "step마다 gradient에 곱해지는 인자")}</th><td><M x="U^{\top} \operatorname{diag}(1 - h_t^2)"/></td><td>{t("forget gate, on the path through the cell state", "forget gate(cell state를 지나는 경로)")}</td></tr>
                    <tr><th>{t("parameters, hidden dimension 256", "파라미터 수, hidden dimension 256")}</th><td>83,234</td><td>306,722</td></tr>
                    <tr><th>{t("held-out loss (nats per character)", "학습에 사용하지 않은 글의 loss(글자당 nat)")}</th><td>0.989</td><td>0.845</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The pages on the RNN and the LSTM train a character-level language model on the same corpus. The gradient of the loss with respect to earlier hidden states explains why the plain RNN learns long dependencies poorly and how the cell state of the LSTM reduces this problem.
            </p>} ko={<p>
                RNN과 LSTM 페이지에서는 같은 corpus로 글자 단위 language model을 학습한다. 앞선 hidden state에 대한 loss의 gradient를 보면 RNN이 long-term dependency를 잘 배우지 못하는 이유와 LSTM의 cell state가 이 문제를 줄이는 방식을 알 수 있다.
            </p>}/>

            <PageTable section="sequence" questions={{
                "word-embeddings": {en: "How are word probabilities estimated from counts, and what do trained word vectors represent?", ko: "횟수로 단어의 확률을 어떻게 추정하며, 학습한 word vector는 무엇을 나타내는가?"},
                "rnn": {en: "How is a sequence summarized in a hidden state, and why does the gradient vanish?", ko: "Sequence를 hidden state에 어떻게 담으며, gradient는 왜 사라지는가?"},
                "lstm": {en: "How do the cell state and the gates preserve the gradient?", ko: "Cell state와 gate는 gradient를 어떻게 유지하는가?"},
            }}/>
        </>
    )
}

export default Sequence
