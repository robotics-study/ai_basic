import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import SequenceLab from "../views/SequenceLab"
import python from "../../../python/ai/sequence/lstm.py?raw"
import typescript from "../engine/lstm.ts?raw"

const Lstm = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                Long Short-Term Memory (LSTM) is a recurrent architecture that mitigates the vanishing gradient by introducing a cell state with
                an additive update and multiplicative gates (Hochreiter &amp; Schmidhuber, 1997). This page derives the architecture from the
                requirement of a constant gradient over time, presents the formulation with a forget gate (Gers et al., 2000), derives the complete
                gradient, and compares an LSTM and an RNN of equal hidden dimension trained on the same corpus.
            </p>} ko={<p>
                LSTM(Long Short-Term Memory)은 덧셈으로 갱신되는 cell state와 곱셈 gate를 도입하여 vanishing gradient를 완화하는 recurrent
                구조이다(Hochreiter &amp; Schmidhuber, 1997). 이 페이지에서는 시간에 따라 gradient가 일정해야 한다는 조건에서 구조를 유도하고,
                forget gate를 포함한 형태(Gers et al., 2000)를 정식화한 뒤, 전체 gradient를 유도한다. 이어서 같은 corpus로 학습한 같은 차원의
                RNN과 비교한다.
            </p>}/>

            <h2>{t("Constant Error Carousel", "Constant error carousel")}</h2>
            <T en={<p>
                The task is the one of the RNN page: predict the next character from a prefix of arbitrary length. There, the gradient was
                multiplied by <M x="U^{\top} D_t"/> at every step. Consider one unit with activation function{" "}
                <M x="\varphi"/> and a single recurrent connection <M x="u"/> to itself, <M x="s_t = \varphi(a_t)"/> with{" "}
                <M x="a_t = u\, s_{t-1} + \text{input}"/>. The factor per step is <M x="u\, \varphi'(a_t)"/>. A gradient that neither
                vanishes nor explodes requires
            </p>} ko={<p>
                문제는 RNN 페이지와 같다. 임의 길이의 앞부분에서 다음 글자를 예측한다. RNN에서는 step마다 gradient에{" "}
                <M x="U^{\top} D_t"/>가 곱해졌다. Activation function이 <M x="\varphi"/>이고 자기 자신으로의 recurrent 연결{" "}
                <M x="u"/> 하나를 갖는 unit <M x="s_t = \varphi(a_t)"/>, <M x="a_t = u\, s_{t-1} + \text{input}"/>을 생각하자. Step마다
                곱해지는 인자는 <M x="u\, \varphi'(a_t)"/>이다. Gradient가 vanishing도 exploding도 하지 않으려면 다음이 필요하다.
            </p>}/>
            <Equation x="u\, \varphi'(a) = 1 \;\; \forall a \quad \Longrightarrow \quad \varphi(a) = \frac{a}{u} + \text{const}, \qquad u = 1: \quad s_t = s_{t-1} + \text{input}" terms={[
                ["s_t", t("state of the unit at step t", "step t에서 unit의 상태")],
                ["a", t("weighted sum of the unit", "unit의 가중합")],
                ["u", t("weight of the recurrent connection of the unit to itself", "unit에서 자기 자신으로 가는 recurrent 연결의 weight")],
                ["\\varphi, \\varphi'", t("activation function and its derivative", "activation function과 그 미분")],
                ["\\text{input}", t("contribution of the current input to the state", "현재 입력이 상태에 더하는 값")],
            ]}/>
            <T en={<>
                <p>
                    Integration shows that the unit must be linear, and the choice <M x="u = 1"/> with constant 0 gives a state that is changed only by addition. Its
                    derivative <M x="\partial s_t / \partial s_{t-1}"/> is exactly 1. Hochreiter and Schmidhuber call this unit the constant
                    error carousel (CEC). It is not sufficient as a network, for three reasons, each of which motivates a gate.
                </p>
                <ul>
                    <li><strong>Input gate.</strong> The same input weight has to write relevant inputs into the state and to protect the stored
                        value from irrelevant ones. The two demands produce conflicting updates. A factor that depends on the context decides whether the state is written.</li>
                    <li><strong>Output gate.</strong> In the same way, the outgoing weight has to transmit the stored value when it is needed and to
                        prevent it from disturbing other units at all other times. A second factor decides whether the state is read.</li>
                    <li><strong>Forget gate.</strong> The state can only accumulate. In a stream without marked ends it can grow without bound, until
                        the tanh that reads it saturates and new inputs have no visible effect. A third factor allows the state to be reset (Gers et al., 2000).</li>
                </ul>
            </>} ko={<>
                <p>
                    적분하면 unit이 선형이어야 함을 알 수 있다. 상수를 0으로 두고 <M x="u = 1"/>로 정하면 덧셈으로만 변하는 상태를 얻는다. 이 상태의
                    미분 <M x="\partial s_t / \partial s_{t-1}"/>은 정확히 1이다. Hochreiter와 Schmidhuber는 이 unit을 constant error
                    carousel(CEC)이라고 한다. 이것만으로는 세 가지 이유로 충분하지 않으며, 각각의 이유에서 gate가 하나씩 도입된다.
                </p>
                <ul>
                    <li><strong>Input gate.</strong> 같은 입력 weight가 관련 있는 입력은 상태에 저장하고, 관련 없는 입력으로부터는 저장된 값을
                        보호해야 한다. 두 요구는 서로 충돌하는 갱신을 만든다. 문맥에 따라 정해지는 인자를 곱하여 상태에 쓸지를 결정한다.</li>
                    <li><strong>Output gate.</strong> 마찬가지로 출력 weight는 필요할 때 저장된 값을 전달하고, 그 밖의 시점에는 다른 unit에 영향을
                        주지 않아야 한다. 두 번째 인자가 상태를 읽을지를 결정한다.</li>
                    <li><strong>Forget gate.</strong> 상태는 누적되기만 한다. 끝이 표시되지 않은 연속 입력에서는 상태가 한없이 커질 수 있고, 상태를
                        읽는 tanh가 saturation되면 새로운 입력의 효과가 나타나지 않는다. 세 번째 인자는 상태를 reset할 수 있게 한다(Gers et al.,
                        2000).</li>
                </ul>
            </>}/>

            <h2>{t("Formulation", "정식화")}</h2>
            <T en={<p>
                The LSTM maintains a cell state <M x="c_t"/> in addition to the hidden state <M x="h_t"/>. Three gates with values in{" "}
                <M x="(0, 1)"/> are computed from the current input and the previous hidden state:
            </p>} ko={<p>
                LSTM은 hidden state <M x="h_t"/>와 별도로 cell state <M x="c_t"/>를 유지한다. 값이 <M x="(0, 1)"/>에 속하는 gate 세 개를 현재
                입력과 이전 hidden state로 계산한다.
            </p>}/>
            <Equation x="\begin{aligned} f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f) \\ i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i) \\ o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o) \\ g_t &= \tanh(W_g x_t + U_g h_{t-1} + b_g) \\ c_t &= f_t \odot c_{t-1} + i_t \odot g_t \\ h_t &= o_t \odot \tanh(c_t) \end{aligned}" terms={[
                ["x_t", t("input at step t, a one-hot vector", "step t의 입력. one-hot 벡터")],
                ["h_t", t("hidden state at step t", "step t의 hidden state")],
                ["c_t", t("new term: cell state at step t", "새로 추가된 항. step t의 cell state")],
                ["f_t", t("new term: forget gate, the fraction of the previous cell state that is retained", "새로 추가된 항. forget gate. 이전 cell state를 유지하는 비율")],
                ["i_t", t("new term: input gate, the fraction of the candidate that is written", "새로 추가된 항. input gate. candidate를 cell state에 더하는 비율")],
                ["o_t", t("new term: output gate, the fraction of the cell state that is exposed", "새로 추가된 항. output gate. cell state를 출력하는 비율")],
                ["g_t", t("candidate values", "candidate")],
                ["W_*, U_*, b_*", t("separate weights and biases for f, i, o and g", "f, i, o, g 각각의 weight와 bias")],
                ["\\sigma", t("logistic sigmoid", "logistic sigmoid 함수")],
                ["\\odot", t("element-wise product", "element-wise product")],
            ]}/>
            <T en={<>
                <p>
                    When <M x="f_t = 1"/> and <M x="i_t = 0"/> for some component, that component of the cell state is preserved exactly. In an RNN the
                    state is transformed by <M x="U"/> and tanh at every step, and no comparable identity mapping is available through a gate. When{" "}
                    <M x="f_t = 0"/> and <M x="i_t = 1"/>, the component is replaced by the candidate. The sigmoid reaches the values 0 and 1 only
                    asymptotically, so both cases are limits.
                </p>
                <p>
                    The gates use the sigmoid because they represent fractions. The candidate uses tanh so that the cell state can be
                    increased and decreased. The gates are vectors, so each component of the cell state has its own time scale. If the forget
                    gate has the constant value <M x="f"/>, a stored value decays as <M x="f^k = e^{k \ln f}"/> after <M x="k"/> steps, with a time constant of{" "}
                    <M x="-1/\ln f \approx 1/(1 - f)"/> steps: about 1.4 steps for <M x="f = 0.5"/> and about 100 steps for{" "}
                    <M x="f = 0.99"/>.
                </p>
                <p>
                    For input dimension <M x="m"/> and hidden dimension <M x="n"/>, each of the four rows with weights has{" "}
                    <M x="mn + n^2 + n"/> parameters, the same number as an RNN. The recurrent layer on this page has{" "}
                    <M x="4 \times 74{,}496 = 297{,}984"/> parameters, and the output layer <M x="z_t = V h_t + c"/> adds 8,738, which gives a total of 306,722.
                    Implementations store the four matrices as one matrix with <M x="4n"/> rows and compute all of them in one product.
                </p>
            </>} ko={<>
                <p>
                    어떤 성분에서 <M x="f_t = 1"/>이고 <M x="i_t = 0"/>이면 cell state의 해당 성분은 정확히 보존된다. RNN의 상태는 매 step{" "}
                    <M x="U"/>와 tanh로 변환되며, gate를 통해 identity mapping이 되는 경우가 없다. <M x="f_t = 0"/>이고 <M x="i_t = 1"/>이면
                    해당 성분은 candidate로 대체된다. Sigmoid의 값은 0과 1에 한없이 가까워질 뿐 도달하지는 않으므로 두 경우는 모두 극한이다.
                </p>
                <p>
                    Gate는 비율을 나타내므로 sigmoid를 사용한다. Candidate는 cell state를 증가시킬 수도, 감소시킬 수도 있어야 하므로 tanh를 사용한다.
                    Gate는 벡터이므로 cell state의 성분마다 time scale이 다르다. Forget gate가 일정한 값 <M x="f"/>이면 저장된 값은{" "}
                    <M x="k"/> step 뒤에 <M x="f^k = e^{k \ln f}"/>배로 감소하며, time constant는{" "}
                    <M x="-1/\ln f \approx 1/(1 - f)"/> step이다. <M x="f = 0.5"/>이면 약 1.4 step, <M x="f = 0.99"/>이면 약 100 step이다.
                </p>
                <p>
                    입력의 차원이 <M x="m"/>, hidden state의 차원이 <M x="n"/>일 때 weight를 갖는 네 식은 각각{" "}
                    <M x="mn + n^2 + n"/>개의 파라미터를 가지며, 이는 RNN 하나와 같은 수이다. 이 페이지의 recurrent layer는{" "}
                    <M x="4 \times 74{,}496 = 297{,}984"/>개, output layer <M x="z_t = V h_t + c"/>는 8,738개이므로 모두 306,722개이다. 구현에서는
                    네 행렬을 행이 <M x="4n"/>개인 행렬 하나로 저장하고 한 번의 곱으로 함께 계산한다.
                </p>
            </>}/>
            <Example title={t("one step of a scalar LSTM", "스칼라 LSTM의 한 step")}>
                <T en={<p>
                    Let <M x="x_t = 1"/>, <M x="h_{t-1} = 0.5"/> and <M x="c_{t-1} = 1"/>, with the weights in the table. Each row computes{" "}
                    <M x="a = W x_t + U h_{t-1} + b"/> and applies its activation function.
                </p>} ko={<p>
                    <M x="x_t = 1"/>, <M x="h_{t-1} = 0.5"/>, <M x="c_{t-1} = 1"/>이고 weight는 표와 같다. 각 행은{" "}
                    <M x="a = W x_t + U h_{t-1} + b"/>를 계산하고 해당 activation function을 적용한다.
                </p>}/>
                <table>
                    <thead><tr><th></th><th><M x="W"/></th><th><M x="U"/></th><th><M x="b"/></th><th><M x="a"/></th><th>{t("value", "값")}</th></tr></thead>
                    <tbody>
                        <tr><th>forget gate</th><td>1</td><td>1</td><td>0.5</td><td>2</td><td><M x="f_t = \sigma(2) = 0.8808"/></td></tr>
                        <tr><th>input gate</th><td>0</td><td>−2</td><td>0</td><td>−1</td><td><M x="i_t = \sigma(-1) = 0.2689"/></td></tr>
                        <tr><th>output gate</th><td>0.5</td><td>1</td><td>0</td><td>1</td><td><M x="o_t = \sigma(1) = 0.7311"/></td></tr>
                        <tr><th>candidate</th><td>1</td><td>−1</td><td>0</td><td>0.5</td><td><M x="g_t = \tanh(0.5) = 0.4621"/></td></tr>
                    </tbody>
                </table>
                <T en={<>
                    <p>
                        The new cell state is <M x="c_t = 0.8808 \times 1 + 0.2689 \times 0.4621 = 0.8808 + 0.1243 = 1.0051"/>. The new hidden state is{" "}
                        <M x="h_t = 0.7311 \times \tanh(1.0051) = 0.7311 \times 0.7637 = 0.5583"/>.
                    </p>
                    <p>
                        With <M x="h_{t-1}"/> held fixed, <M x="\partial c_t / \partial c_{t-1} = f_t = 0.8808"/>. If the forget gate kept this value,
                        the factor over 20 steps would be <M x="0.8808^{20} = 0.079"/>. For the scalar RNN with <M x="u = 0.5"/> of the previous page, the same
                        distance gives at most <M x="0.5^{20} \approx 10^{-6}"/>.
                    </p>
                </>} ko={<>
                    <p>
                        새 cell state는 <M x="c_t = 0.8808 \times 1 + 0.2689 \times 0.4621 = 0.8808 + 0.1243 = 1.0051"/>이다. 새 hidden state는{" "}
                        <M x="h_t = 0.7311 \times \tanh(1.0051) = 0.7311 \times 0.7637 = 0.5583"/>이다.
                    </p>
                    <p>
                        <M x="h_{t-1}"/>을 고정하면 <M x="\partial c_t / \partial c_{t-1} = f_t = 0.8808"/>이다. Forget gate가 이 값을 유지하면 20
                        step에 걸친 인자는 <M x="0.8808^{20} = 0.079"/>이다. 이전 페이지의 <M x="u = 0.5"/>인 스칼라 RNN에서는 같은 거리에서 최대{" "}
                        <M x="0.5^{20} \approx 10^{-6}"/>이다.
                    </p>
                </>}/>
            </Example>

            <h2>{t("Gradient Along the Cell State", "Cell state를 따르는 gradient")}</h2>
            <T en={<p>
                Consider first only the path through the cell state and treat the gates as constants. Since the update is additive,{" "}
                <M x="\partial c_s / \partial c_{s-1} = \operatorname{diag}(f_s)"/>, and therefore
            </p>} ko={<p>
                먼저 cell state를 통과하는 경로만 고려하고 gate를 상수로 취급하자. 갱신이 덧셈이므로{" "}
                <M x="\partial c_s / \partial c_{s-1} = \operatorname{diag}(f_s)"/>이고, 따라서 다음이 성립한다.
            </p>}/>
            <Equation x="\left. \frac{\partial c_T}{\partial c_t} \right|_{\text{cell path}} = \operatorname{diag}\!\left( \prod_{s=t+1}^{T} f_s \right)" terms={[
                ["c_T, c_t", t("cell states at steps T and t < T", "step T와 step t < T의 cell state")],
                ["f_s", t("forget gate at step s, multiplied element-wise", "step s의 forget gate. 원소별로 곱한다")],
                ["\\operatorname{diag}", t("diagonal matrix formed from a vector", "벡터로 만든 대각행렬")],
            ]}/>
            <T en={<p>
                The expression contains no repeated product of <M x="U"/>. If a component of the forget gate stays above{" "}
                <M x="1 - \varepsilon"/>, its factor is at least <M x="(1 - \varepsilon)^{T-t} \ge 1 - \varepsilon (T - t)"/> by
                Bernoulli's inequality. The complete gradient also contains the paths through the hidden state, on which all four rows of the formulation depend.
            </p>} ko={<p>
                이 식에는 <M x="U"/>의 반복 곱이 없다. Forget gate의 한 성분이 계속 <M x="1 - \varepsilon"/>보다 크면 Bernoulli 부등식에 의해 그
                성분의 인자는 <M x="(1 - \varepsilon)^{T-t} \ge 1 - \varepsilon (T - t)"/>를 만족한다. 전체 gradient에는 hidden state를
                통과하는 경로도 포함된다. 정식화의 네 식이 모두 hidden state에 의존하기 때문이다.
            </p>}/>
            <Theorem title={t("backpropagation through time for the LSTM", "LSTM의 backpropagation through time")}>
                <T en={<p>
                    Let <M x="\bar c_t"/> and <M x="\bar h_t"/> be the gradients of the total loss with respect to <M x="c_t"/> and <M x="h_t"/>. Both are 0 for{" "}
                    <M x="t = T + 1"/>, and
                </p>} ko={<p>
                    <M x="\bar c_t"/>와 <M x="\bar h_t"/>를 전체 loss의 <M x="c_t"/>와 <M x="h_t"/>에 대한 gradient라 하자.{" "}
                    <M x="t = T + 1"/>에서는 둘 다 0이고, 다음이 성립한다.
                </p>}/>
                <Equation x="\begin{aligned} \bar c_t &= \bar h_t \odot o_t \odot (1 - \tanh^2 c_t) + f_{t+1} \odot \bar c_{t+1} \\ \bar h_t &= V^{\top}(p_t - x_{t+1}) + U_f^{\top}\big(\bar c_{t+1} \odot c_t \odot f_{t+1} \odot (1 - f_{t+1})\big) \\ &\quad + U_i^{\top}\big(\bar c_{t+1} \odot g_{t+1} \odot i_{t+1} \odot (1 - i_{t+1})\big) \\ &\quad + U_g^{\top}\big(\bar c_{t+1} \odot i_{t+1} \odot (1 - g_{t+1}^2)\big) \\ &\quad + U_o^{\top}\big(\bar h_{t+1} \odot \tanh(c_{t+1}) \odot o_{t+1} \odot (1 - o_{t+1})\big) \end{aligned}" terms={[
                    ["\\bar c_t, \\bar h_t", t("new terms: gradients of the total loss with respect to the cell state and the hidden state", "새로 추가된 항. 전체 loss의 cell state와 hidden state에 대한 gradient")],
                    ["f, i, o, g", t("forget, input and output gates and candidate at the indicated step", "표시된 step의 forget gate, input gate, output gate, candidate")],
                    ["U_f, U_i, U_g, U_o", t("hidden-to-hidden weights of the gates and the candidate", "gate와 candidate 각각의 hidden state 사이 weight")],
                    ["V", t("weights of the output layer", "output layer의 weight")],
                    ["p_t", t("predicted distribution of the next character", "다음 글자의 예측 분포")],
                    ["x_{t+1}", t("one-hot vector of the actual next character", "실제 다음 글자의 one-hot 벡터")],
                    ["\\odot", t("element-wise product", "element-wise product")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>The cell state <M x="c_t"/> affects the loss through <M x="h_t = o_t \odot \tanh(c_t)"/> and through{" "}
                        <M x="c_{t+1} = f_{t+1} \odot c_t + i_{t+1} \odot g_{t+1}"/>. The derivatives of the two are{" "}
                        <M x="\operatorname{diag}(o_t \odot (1 - \tanh^2 c_t))"/> and <M x="\operatorname{diag}(f_{t+1})"/>, which gives the first line.</li>
                    <li>The hidden state <M x="h_t"/> affects the loss through the scores <M x="z_t = V h_t + c"/>, which gives the first term of the second line as in the
                        RNN, and through the four weighted sums of step <M x="t+1"/>.</li>
                    <li>For the forget gate, <M x="\sigma' = \sigma(1 - \sigma)"/> and{" "}
                        <M x="\partial c_{t+1} / \partial f_{t+1} = \operatorname{diag}(c_t)"/>. The gradient with respect to its weighted sum is{" "}
                        <M x="\bar c_{t+1} \odot c_t \odot f_{t+1} \odot (1 - f_{t+1})"/>, and multiplication by <M x="U_f^{\top}"/>{" "}
                        gives its contribution to <M x="\bar h_t"/>.</li>
                    <li>The input gate multiplies <M x="g_{t+1}"/> and the candidate multiplies <M x="i_{t+1}"/>, with{" "}
                        <M x="\tanh' = 1 - \tanh^2"/> for the latter. The output gate affects only <M x="h_{t+1}"/>, with the factor{" "}
                        <M x="\tanh(c_{t+1})"/>. The contributions add up.</li>
                </ol>} ko={<ol>
                    <li>Cell state <M x="c_t"/>는 <M x="h_t = o_t \odot \tanh(c_t)"/>와{" "}
                        <M x="c_{t+1} = f_{t+1} \odot c_t + i_{t+1} \odot g_{t+1}"/>을 통해 loss에 영향을 준다. 두 식의 미분은 각각{" "}
                        <M x="\operatorname{diag}(o_t \odot (1 - \tanh^2 c_t))"/>와 <M x="\operatorname{diag}(f_{t+1})"/>이며, 이로부터 첫째
                        줄을 얻는다.</li>
                    <li>Hidden state <M x="h_t"/>는 score <M x="z_t = V h_t + c"/>를 통해 loss에 영향을 주며, RNN과 같이 둘째 줄의 첫 항이 된다. 또한
                        step <M x="t+1"/>의 네 가중합을 통해서도 영향을 준다.</li>
                    <li>Forget gate에서는 <M x="\sigma' = \sigma(1 - \sigma)"/>이고{" "}
                        <M x="\partial c_{t+1} / \partial f_{t+1} = \operatorname{diag}(c_t)"/>이다. 가중합에 대한 gradient는{" "}
                        <M x="\bar c_{t+1} \odot c_t \odot f_{t+1} \odot (1 - f_{t+1})"/>이고, <M x="U_f^{\top}"/>을 곱하면{" "}
                        <M x="\bar h_t"/>에 대한 기여가 된다.</li>
                    <li>Input gate는 <M x="g_{t+1}"/>에, candidate는 <M x="i_{t+1}"/>에 곱해지며, candidate에는{" "}
                        <M x="\tanh' = 1 - \tanh^2"/>을 사용한다. Output gate는 <M x="h_{t+1}"/>에만 영향을 주고 인자는{" "}
                        <M x="\tanh(c_{t+1})"/>이다. 모든 기여를 더한다.</li>
                </ol>}/>
            </Proof>
            <T en={<>
                <p>These equations delimit what the cell state guarantees:</p>
                <ul>
                    <li>In the original LSTM without forget gate, the factor on the cell path is exactly 1. Hochreiter and Schmidhuber (1997) also set
                        the gradient to 0 where it leaves the memory cell through the gates and the candidate. Within the cell, the error is then constant over any number of steps. With
                        the complete gradient, only the contribution of the cell path has this property.</li>
                    <li>With a forget gate, <M x="f_s < 1"/>, so the contribution decays. The vanishing gradient is mitigated and not eliminated. The
                        network can, however, learn the rate of decay for each component, whereas in an RNN it follows from <M x="U"/> and the saturation of the units.</li>
                    <li>The remaining terms of <M x="\bar h_t"/> contain products of the matrices <M x="U_*^{\top}"/> over time. They can vanish or
                        grow as in an RNN. The LSTM therefore does not exclude exploding gradients, and gradient clipping is still used.</li>
                    <li>A gradient that reaches a distant step is useful only if the input gate was open there. For <M x="i_t \approx 0"/> the
                        factors of <M x="i_t"/> suppress the gradients of the candidate and of the input gate.</li>
                </ul>
            </>} ko={<>
                <p>이 식에서 cell state가 보장하는 것의 범위를 알 수 있다.</p>
                <ul>
                    <li>Forget gate가 없는 최초의 LSTM에서는 cell path의 인자가 정확히 1이다. Hochreiter와 Schmidhuber(1997)는 gradient가 gate와
                        candidate를 통해 memory cell을 벗어나는 지점에서 gradient를 0으로 두었다. 이 경우 cell 안의 error는 step 수와 무관하게 일정하다.
                        전체 gradient를 사용하면 cell path의 기여만 이 성질을 갖는다.</li>
                    <li>Forget gate가 있으면 <M x="f_s < 1"/>이므로 이 기여는 감소한다. 따라서 vanishing gradient는 완화될 뿐 제거되지는 않는다. 다만
                        신경망이 성분마다 감소율을 학습할 수 있다. RNN의 감소율은 <M x="U"/>와 unit의 saturation에 의해 정해진다.</li>
                    <li><M x="\bar h_t"/>의 나머지 항에는 시간에 따른 행렬 <M x="U_*^{\top}"/>의 곱이 포함되며, RNN에서처럼 감소하거나 증가할 수 있다.
                        따라서 LSTM도 exploding gradient를 배제하지 못하며 gradient clipping을 함께 사용한다.</li>
                    <li>먼 step에 도달한 gradient는 그 step에서 input gate가 열려 있을 때만 유용하다. <M x="i_t \approx 0"/>이면{" "}
                        <M x="i_t"/>가 곱해지는 candidate와 input gate의 gradient가 거의 0이 된다.</li>
                </ul>
            </>}/>

            <Algorithm code={`def lstm_step(x, h, c):
    f, i, o ← σ(W x + U h + b)   for each gate     # 1
    g ← tanh(W_g x + U_g h + b_g)                  # 2
    c ← f ⊙ c + i ⊙ g                              # 3
    h ← o ⊙ tanh(c)                                # 4
    return h, c`} steps={[
                {
                    en: "Each gate has its own weights and takes values between 0 and 1.",
                    ko: "Gate마다 weight가 따로 있으며 값은 0과 1 사이이다.",
                },
                {
                    en: "The candidate values are computed from the same inputs.",
                    ko: "같은 입력에서 candidate value를 계산한다.",
                },
                {
                    en: "The cell state is updated by addition. The forget gate scales the old content and the input gate scales the candidate.",
                    ko: "Cell state는 덧셈으로 갱신한다. Forget gate는 이전 내용에, input gate는 candidate에 곱한다.",
                },
                {
                    en: "The output gate selects the part of the cell state that the next step and the output layer read.",
                    ko: "Output gate는 cell state 가운데 다음 step과 output layer가 읽을 부분을 정한다.",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the layers of the network at one time step. The chart compares the two models by the norm of the
                gradient of the loss with respect to the state at different time steps, divided by its value at the last step. The state is{" "}
                <M x="h_t"/> for the RNN and the cell state <M x="c_t"/> for the LSTM.
            </p>} ko={<p>
                그림 1은 한 time step에서의 layer 구조이다. 그래프는 loss의 상태에 대한 gradient의 norm을 time step별로 구하고 마지막 step의 값으로
                나누어 두 모델을 비교한다. 상태는 RNN에서 <M x="h_t"/>, LSTM에서 cell state <M x="c_t"/>이다.
            </p>}/>
            <SequenceLab kind="lstm"/>

            <h2>{t("Comparison with the RNN", "RNN과의 비교")}</h2>
            <T en={<p>
                Both models have hidden dimension 256 and were trained for 6,000 steps on the same data with the same optimizer
                settings. Table 1 reports the median of this ratio over 100 random windows of 100 characters from held-out
                text, with the actual next character as the target.
            </p>} ko={<p>
                두 모델의 hidden dimension은 256으로 같고, 같은 데이터와 같은 optimizer 설정으로 6,000 step 학습했다. 표 1은 학습에 사용하지 않은 글에서 무작위로
                추출한 길이 100의 구간 100개에 대해, 실제 다음 글자를 target으로 측정한 이 비율의 중앙값이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Median gradient norm by distance, divided by its value at the last step", "표 1. 거리에 따른 gradient norm의 중앙값. 마지막 step의 값으로 나눔")}</caption>
                <thead><tr><th>{t("distance (characters)", "거리(글자 수)")}</th><th>5</th><th>10</th><th>20</th><th>40</th><th>80</th></tr></thead>
                <tbody>
                    <tr><th>RNN</th><td>0.34</td><td>0.12</td><td>0.021</td><td>0.0005</td><td>&lt; 0.0001</td></tr>
                    <tr><th>LSTM</th><td>0.39</td><td>0.17</td><td>0.062</td><td>0.024</td><td>0.0083</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The held-out loss is 0.845 nats per character for the LSTM and 0.989 for the RNN. The comparison controls for hidden dimension and
                not for model size. The LSTM has 306,722 parameters and the RNN 83,234, so the difference in loss cannot be attributed to the
                gating mechanism alone. Each model was trained with a single random seed.
            </p>} ko={<p>
                학습에 사용하지 않은 글에서의 loss는 글자당 LSTM이 0.845 nat, RNN이 0.989 nat이다. 이 비교는 hidden dimension을 통제한 것이며 모델 크기를
                통제한 것은 아니다. 파라미터 수는 LSTM이 306,722개, RNN이 83,234개이므로 loss의 차이를 gating mechanism만의 효과로 해석할 수 없다. 각 모델은
                하나의 random seed로 학습했다.
            </p>}/>

            <T en={<p>
                Over the first 10,000 held-out characters, the mean of the forget gate over all 256 components is 0.48. It is above 0.9 in 17% of
                all cases and below 0.1 in 19%. The average component thus forgets within a few steps, and the gradient at long distances is
                carried by the minority with a forget gate near 1. This agrees with the table: at a distance of 5 the two models are similar, and the difference
                appears at 20 or more.
            </p>} ko={<p>
                학습에 사용하지 않은 글의 처음 10,000글자에서 256개 성분 전체에 대한 forget gate의 평균은 0.48이다. 전체의 17%에서 0.9보다 크고, 19%에서
                0.1보다 작다. 평균적인 성분은 몇 step 안에 내용을 잊으며, 먼 거리의 gradient는 forget gate가 1에 가까운 일부 성분이 전달한다. 이는
                표의 결과와 일치한다. 거리 5에서는 두 모델이 비슷하고, 20 이상에서 차이가 나타난다.
            </p>}/>

            <h2>{t("Initialization of the Forget Gate", "Forget gate의 initialization")}</h2>
            <T en={<p>
                With weights near 0 and <M x="b_f = 0"/>, every forget gate starts near <M x="\sigma(0) = 0.5"/>, and the cell path transmits{" "}
                <M x="0.5^{10} \approx 0.001"/> of the gradient over 10 steps. A network in this state receives almost no signal that a longer memory would be
                useful. With <M x="b_f = 1"/> the initial value is <M x="\sigma(1) = 0.731"/> and the factor is{" "}
                <M x="0.731^{10} = 0.044"/>, which is 45 times larger. Jozefowicz et al. (2015) report that a forget-gate bias of 1 closes the gap between the LSTM and
                the GRU, described below, in their experiments. The models on this page use the default initialization of PyTorch, whose biases are
                random values around 0, and do not apply this technique.
            </p>} ko={<p>
                Weight가 0에 가깝고 <M x="b_f = 0"/>이면 모든 forget gate는 <M x="\sigma(0) = 0.5"/> 근처에서 시작하며, cell path는 10 step에
                걸쳐 gradient의 <M x="0.5^{10} \approx 0.001"/>배만 전달한다. 이 상태의 신경망은 더 긴 기억이 유용하다는 신호를 거의 받지 못한다.{" "}
                <M x="b_f = 1"/>로 두면 초깃값은 <M x="\sigma(1) = 0.731"/>이고 인자는 <M x="0.731^{10} = 0.044"/>로 45배 크다. Jozefowicz et
                al.(2015)은 forget gate의 bias를 1로 두면 실험에서 LSTM과 뒤에 설명할 GRU의 성능 차이가 없어진다고 보고했다. 이 페이지의 모델은
                PyTorch의 기본 initialization을 사용했다. 이때 bias는 0 근처의 무작위 값이며, 이 기법은 적용하지 않았다.
            </p>}/>

            <h2>{t("Peephole Connections and the GRU", "Peephole connection과 GRU")}</h2>
            <T en={<p>
                In the formulation above, the gates observe the cell state only through <M x="h_{t-1}"/>. If the output gate is closed, they
                receive no information about it. Peephole connections give each gate direct access to its own component of the cell state (Gers &amp; Schmidhuber, 2000):
            </p>} ko={<p>
                위의 정식화에서 gate는 <M x="h_{t-1}"/>을 통해서만 cell state를 관찰한다. Output gate가 닫혀 있으면 gate는 cell state에 관한 정보를 받지
                못한다. Peephole connection은 각 gate가 cell state의 해당 성분을 직접 읽게 한다(Gers &amp; Schmidhuber, 2000).
            </p>}/>
            <Equation x="\begin{aligned} f_t &= \sigma(W_f x_t + U_f h_{t-1} + w_f \odot c_{t-1} + b_f) \\ i_t &= \sigma(W_i x_t + U_i h_{t-1} + w_i \odot c_{t-1} + b_i) \\ o_t &= \sigma(W_o x_t + U_o h_{t-1} + w_o \odot c_t + b_o) \end{aligned}" terms={[
                ["w_f, w_i, w_o", t("new terms: peephole weights, vectors of dimension n", "새로 추가된 항. peephole weight. n차원 벡터")],
                ["c_{t-1}, c_t", t("cell state before and after the update. The output gate is computed last and reads the updated state", "갱신 전과 후의 cell state. output gate는 마지막에 계산되며 갱신된 상태를 읽는다")],
                ["f_t, i_t, o_t", t("forget, input and output gates", "forget gate, input gate, output gate")],
                ["x_t, h_{t-1}", t("input and previous hidden state", "입력과 이전 hidden state")],
                ["W_*, U_*, b_*", t("weights and biases of each gate", "각 gate의 weight와 bias")],
                ["\\sigma, \\odot", t("logistic sigmoid and element-wise product", "logistic sigmoid 함수와 element-wise product")],
            ]}/>
            <T en={<p>
                They were introduced for tasks that require precise timing. In a comparison of eight variants on three tasks, Greff et
                al. (2015) found that removing them did not significantly reduce performance, whereas the forget gate and the output
                activation function were the most critical components. The gated recurrent unit (GRU, Cho et al., 2014) removes the separate cell state and uses two gates:
            </p>} ko={<p>
                이 연결은 정확한 timing이 필요한 문제를 위해 도입되었다. Greff et al.(2015)은 세 task에서 여덟 가지 변형을 비교하여, 이 연결을 제거해도
                성능이 유의하게 낮아지지 않으며 forget gate와 output activation function이 가장 중요한 구성 요소임을 보였다. Gated recurrent
                unit(GRU, Cho et al., 2014)은 별도의 cell state를 없애고 gate 두 개를 사용한다.
            </p>}/>
            <Equation x="\begin{aligned} r_t &= \sigma(W_r x_t + U_r h_{t-1} + b_r), \qquad z_t = \sigma(W_z x_t + U_z h_{t-1} + b_z) \\ \tilde h_t &= \tanh\big(W x_t + U (r_t \odot h_{t-1}) + b\big), \qquad h_t = z_t \odot h_{t-1} + (1 - z_t) \odot \tilde h_t \end{aligned}" terms={[
                ["r_t", t("new term: reset gate, the fraction of the previous state that enters the candidate", "새로 추가된 항. reset gate. 이전 상태가 candidate 계산에 들어가는 비율")],
                ["z_t", t("new term: update gate, the fraction of the previous state that is retained. It is not the score vector of the output layer", "새로 추가된 항. update gate. 이전 상태를 유지하는 비율. output layer의 score 벡터가 아니다")],
                ["\\tilde h_t", t("candidate state", "candidate 상태")],
                ["h_t", t("hidden state, which also serves as the memory", "hidden state. memory의 역할도 한다")],
                ["x_t", t("input at step t", "step t의 입력")],
                ["W_*, U_*, b_*, W, U, b", t("weights and biases of the gates and the candidate", "gate와 candidate의 weight와 bias")],
            ]}/>
            <T en={<p>
                The update gate plays the role of the forget gate, with the input gate fixed to <M x="1 - z_t"/>. With constant gates the derivative of{" "}
                <M x="h_t"/> along the additive path is <M x="\operatorname{diag}(z_t)"/>, so the analysis of the cell path carries over. Because{" "}
                <M x="h_t"/> is a convex combination of <M x="h_{t-1}"/> and a value in <M x="(-1, 1)"/>, the state remains bounded. The layer has{" "}
                <M x="3(mn + n^2 + n)"/> parameters, three quarters of an LSTM layer of equal dimension. Some papers and
                libraries exchange the roles of <M x="z_t"/> and <M x="1 - z_t"/>. Chung et al. (2014) found the performance of the two
                units comparable, and both better than units with tanh alone. The choice between them is therefore usually made by validation on the
                task and by the available memory.
            </p>} ko={<p>
                Update gate는 forget gate의 역할을 하며, input gate를 <M x="1 - z_t"/>로 고정한 것에 해당한다. Gate를 상수로 취급하면 덧셈 경로를 따르는{" "}
                <M x="h_t"/>의 미분은 <M x="\operatorname{diag}(z_t)"/>이므로 cell path의 분석이 그대로 적용된다. <M x="h_t"/>는{" "}
                <M x="h_{t-1}"/>과 <M x="(-1, 1)"/>에 속하는 값의 convex combination이므로 상태가 유계이다. 파라미터는{" "}
                <M x="3(mn + n^2 + n)"/>개로, 차원이 같은 LSTM layer의 4분의 3이다. 논문이나 library에 따라 <M x="z_t"/>와{" "}
                <M x="1 - z_t"/>의 역할이 반대인 경우가 있다. Chung et al.(2014)의 실험에서 두 unit의 성능은 비슷했으며, 둘 다 tanh만 사용하는 unit보다
                좋았다. 따라서 둘 중의 선택은 보통 해당 task의 validation 결과와 사용할 수 있는 메모리에 따라 정한다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                The entire prefix is still compressed into vectors of fixed dimension, and computation remains sequential in time. For equal hidden dimension, a
                step costs about four times as much as a step of the RNN. Attention addresses the first two limitations by retaining all previous states and computing a weighted
                combination of them.
            </p>} ko={<p>
                과거의 입력 전체는 여전히 고정된 차원의 벡터로 압축되며, 계산은 시간 순서대로만 진행할 수 있다. Hidden dimension이 같을 때 한 step의
                계산량은 RNN의 약 네 배이다. Attention은 이전 상태를 모두 유지하고 그 가중합을 계산하는 방식으로 앞의 두 한계를 다룬다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/sequence/lstm.py", code: python}, {path: "document/src/engine/lstm.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>S. Hochreiter, J. Schmidhuber, <a href="https://doi.org/10.1162/neco.1997.9.8.1735">Long Short-Term Memory</a>, Neural Computation, 1997.</li>
                <li>F. A. Gers, J. Schmidhuber, F. Cummins, <a href="https://doi.org/10.1162/089976600300015015">Learning to Forget: Continual Prediction with LSTM</a>, Neural Computation, 2000.</li>
                <li>F. A. Gers, J. Schmidhuber, <a href="https://doi.org/10.1109/IJCNN.2000.861302">Recurrent nets that time and count</a>, IJCNN 2000.</li>
                <li>K. Cho et al., <a href="https://arxiv.org/abs/1406.1078">Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation</a>, 2014.</li>
                <li>J. Chung, C. Gulcehre, K. Cho, Y. Bengio, <a href="https://arxiv.org/abs/1412.3555">Empirical Evaluation of Gated Recurrent Neural Networks on Sequence Modeling</a>, 2014.</li>
                <li>R. Jozefowicz, W. Zaremba, I. Sutskever, <a href="https://proceedings.mlr.press/v37/jozefowicz15.html">An Empirical Exploration of Recurrent Network Architectures</a>, ICML 2015.</li>
                <li>K. Greff, R. K. Srivastava, J. Koutník, B. R. Steunebrink, J. Schmidhuber, <a href="https://arxiv.org/abs/1503.04069">LSTM: A Search Space Odyssey</a>, 2015.</li>
            </ul>
        </>
    )
}

export default Lstm
