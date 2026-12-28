import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import SequenceLab from "../views/SequenceLab"
import python from "../../../python/ai/sequence/rnn.py?raw"
import typescript from "../engine/rnn.ts?raw"

const Rnn = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A recurrent neural network (RNN) processes a sequence by updating a hidden state with the same transition function at every
                time step (Elman, 1990). This page formulates the RNN as a character-level language model, derives backpropagation through time,
                proves a bound on the gradient over long distances, and measures the vanishing gradient on a model with 83,234 parameters
                trained on the TinyStories corpus (Eldan &amp; Li, 2023). The softmax and the cross-entropy are derived on the page <PageLink slug="linear-models"/>, and backpropagation on the page <PageLink slug="backpropagation"/>.
            </p>} ko={<p>
                RNN(recurrent neural network)은 모든 time step에서 같은 transition function으로 hidden state를 갱신하며 sequence를
                처리하는 신경망이다(Elman, 1990). 이 페이지에서는 RNN을 글자 단위 language model로 정식화하고, backpropagation through time을
                유도하며, 먼 거리에서 gradient의 상한을 증명한다. 이어서 TinyStories corpus(Eldan &amp; Li, 2023)로 학습한 파라미터 83,234개의
                모델에서 vanishing gradient를 측정한다. Softmax와 cross-entropy는 <PageLink slug="linear-models"/> 페이지에서, backpropagation은 <PageLink slug="backpropagation"/> 페이지에서 유도한다.
            </p>}/>

            <h2>{t("Sequence Prediction", "Sequence prediction 문제")}</h2>
            <T en={<>
                <p>
                    Let <M x="x_1, \dots, x_T"/> be a text whose elements belong to an alphabet of 34 characters. The length <M x="T"/> differs between
                    texts. A language model assigns a probability to every text. The product rule of probability factorizes it without any assumption:
                </p>
            </>} ko={<>
                <p>
                    <M x="x_1, \dots, x_T"/>를 글자 34개로 이루어진 alphabet의 원소로 구성된 글이라 하자. 길이 <M x="T"/>는 글마다 다르다.
                    Language model은 모든 글에 확률을 부여한다. 확률의 곱셈 정리에 의해 이 확률은 아무 가정 없이 다음과 같이 분해된다.
                </p>
            </>}/>
            <Equation x="p(x_1, \dots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1})" terms={[
                ["x_t", t("character at step t", "step t의 글자")],
                ["T", t("length of the text", "글의 길이")],
                ["p(x_t \\mid x_1, \\dots, x_{t-1})", t("probability of character t given all preceding characters", "앞의 모든 글자가 주어졌을 때 t번째 글자의 확률")],
            ]}/>
            <T en={<p>
                It suffices to predict the next character from a prefix of arbitrary length. A table of these probabilities is not feasible, since there are{" "}
                <M x="34^{k}"/> prefixes of length <M x="k"/>. The page <PageLink slug="word-embeddings"/> treats models that read a fixed number of preceding symbols. Restricting a model to the last{" "}
                <M x="k"/> characters excludes every dependency longer than <M x="k"/>, and a fully connected layer on this window has
                separate weights for each position, so that a pattern learned at one position is not available at another. The RNN removes both restrictions by
                sharing its parameters over time.
            </p>} ko={<p>
                따라서 임의 길이의 앞부분이 주어졌을 때 다음 글자를 예측하면 된다. 길이가 <M x="k"/>인 앞부분은 <M x="34^{k}"/>가지이므로 이 확률을
                표로 저장할 수는 없다. 앞의 기호를 정해진 수만큼만 읽는 모델은 <PageLink slug="word-embeddings"/> 페이지에서 다룬다. 입력을 마지막 <M x="k"/>글자로 제한하면 <M x="k"/>보다
                긴 dependency를 표현할 수 없다. 이 구간에 fully connected layer를 적용하면 위치마다 weight가 다르므로, 한 위치에서 학습한 패턴을 다른
                위치에서 사용할 수 없다. RNN은 시간에 대해 파라미터를 공유하여 두 제한을 없앤다.
            </p>}/>

            <h2>{t("Formulation", "정식화")}</h2>
            <T en={<p>Given the characters <M x="x_1, \dots, x_t"/>, the model computes the scores of the next character as</p>}
               ko={<p>글자 <M x="x_1, \dots, x_t"/>가 주어졌을 때 다음 글자의 score는 다음과 같이 계산한다.</p>}/>
            <Equation x="h_t = \tanh(W x_t + U h_{t-1} + b), \qquad z_t = V h_t + c, \qquad h_0 = 0" terms={[
                ["x_t", t("character at step t, a one-hot vector of length 34", "t번째 글자. 길이 34의 one-hot 벡터")],
                ["h_t", t("hidden state at step t, of dimension 256", "step t의 hidden state. 256차원")],
                ["W", t("input-to-hidden weights, 256 × 34", "입력에서 hidden state로의 weight. 256 × 34")],
                ["U", t("hidden-to-hidden weights, 256 × 256", "hidden state 사이의 weight. 256 × 256")],
                ["V", t("hidden-to-output weights, 34 × 256", "hidden state에서 출력으로의 weight. 34 × 256")],
                ["b, c", t("bias vectors", "bias 벡터")],
                ["z_t", t("scores of character t + 1", "t + 1번째 글자의 score")],
            ]}/>
            <T en={<>
                <p>
                    The parameters <M x="W, U, V, b, c"/> do not depend on <M x="t"/>, so the number of parameters is independent of the sequence
                    length. For input dimension <M x="m"/> and hidden dimension <M x="n"/> it is <M x="mn + n^2 + n"/> for the recurrent layer and{" "}
                    <M x="mn + m"/> for the output layer. Here this is <M x="74{,}496 + 8{,}738 = 83{,}234"/>. The term <M x="W x_t"/> selects one
                    column of <M x="W"/>, and the term <M x="U h_{t-1}"/> mixes all components of the previous state.
                </p>
                <p>
                    The hidden state is a fixed-dimensional summary of the prefix, and the prediction depends on the prefix only through it.
                    Substituting the recurrence into itself gives <M x="h_t"/> as a function of <M x="x_1, \dots, x_t"/>, for example{" "}
                    <M x="h_2 = \tanh(W x_2 + U \tanh(W x_1 + b) + b)"/>. This expansion is called unrolling. The result is a feedforward network
                    with one layer per time step, in which all layers have the same weights and each receives an additional input{" "}
                    <M x="x_t"/>. The depth of this network equals the length of the sequence.
                </p>
            </>} ko={<>
                <p>
                    파라미터 <M x="W, U, V, b, c"/>는 <M x="t"/>에 의존하지 않으므로 파라미터의 수는 sequence의 길이와 무관하다. 입력의 차원이{" "}
                    <M x="m"/>, hidden state의 차원이 <M x="n"/>일 때 recurrent layer의 파라미터는 <M x="mn + n^2 + n"/>개, output layer의
                    파라미터는 <M x="mn + m"/>개이다. 이 페이지에서는 <M x="74{,}496 + 8{,}738 = 83{,}234"/>개이다. <M x="W x_t"/>는{" "}
                    <M x="W"/>의 한 열을 선택하고, <M x="U h_{t-1}"/>는 이전 상태의 모든 성분을 섞는다.
                </p>
                <p>
                    Hidden state는 지금까지의 입력을 고정된 차원으로 요약한 것이며, 예측은 hidden state를 통해서만 과거의 입력에 의존한다. 점화식을
                    자기 자신에 반복해서 대입하면 <M x="h_t"/>를 <M x="x_1, \dots, x_t"/>의 함수로 쓸 수 있다. 예를 들어{" "}
                    <M x="h_2 = \tanh(W x_2 + U \tanh(W x_1 + b) + b)"/>이다. 이렇게 전개하는 것을 unrolling이라고 한다. 그 결과는 time step마다
                    layer 하나를 갖는 feedforward 신경망이며, 모든 layer의 weight가 같고 각 layer가 추가 입력 <M x="x_t"/>를 받는다. 이 신경망의
                    깊이는 sequence의 길이와 같다.
                </p>
            </>}/>

            <h2>{t("Training Objective and Teacher Forcing", "학습 목적함수와 teacher forcing")}</h2>
            <T en={<p>
                The loss is the cross-entropy between the predicted distribution and the character that follows. For a text of <M x="T + 1"/>{" "}
                characters there are <M x="T"/> predictions:
            </p>} ko={<p>
                Loss는 예측 분포와 실제 다음 글자 사이의 cross-entropy이다. 글자가 <M x="T + 1"/>개인 글에서는 예측이 <M x="T"/>개이다.
            </p>}/>
            <Equation x="L = \sum_{t=1}^{T} L_t, \qquad L_t = -\log p_t[x_{t+1}], \qquad p_t = \operatorname{softmax}(z_t)" terms={[
                ["L", t("loss of the text. Training uses its mean, L / T", "글 전체의 loss. 학습에는 평균 L / T를 사용한다")],
                ["L_t", t("loss at step t", "step t의 loss")],
                ["p_t[x_{t+1}]", t("probability assigned to the actual next character", "실제 다음 글자에 부여한 확률")],
                ["z_t", t("scores at step t", "step t의 score")],
                ["T", t("number of predictions", "예측의 수")],
            ]}/>
            <T en={<>
                <p>
                    By the factorization above, <M x="L"/> is the negative logarithm of the probability of the text, given its first character. With natural logarithms the mean is measured in
                    nats per character. Its exponential, the perplexity, is the size of a uniform distribution with the same loss. A uniform prediction has a loss of{" "}
                    <M x="\log 34 = 3.526"/> and a perplexity of 34. The loss of 0.989 measured below corresponds to a perplexity of 2.69.
                </p>
                <p>
                    During training the input at step <M x="t"/> is the actual character of the text, even if the model assigned it a low
                    probability. This procedure is called teacher forcing (Williams &amp; Zipser, 1989). It is consistent with maximum likelihood, because
                    the conditional probabilities are conditioned on the actual prefix. During generation the input is a character sampled by the model. The
                    states can then differ from those seen in training, and errors can accumulate along the sequence (Bengio et al., 2015).
                    Scheduled sampling, proposed in the same paper, replaces an increasing share of the actual inputs by samples of the model
                    during training. The models of this page and of the LSTM page use teacher forcing only.
                </p>
            </>} ko={<>
                <p>
                    위의 분해에 의해 <M x="L"/>은 첫 글자가 주어졌을 때 글 전체의 확률의 로그에 음의 부호를 붙인 값이다. 자연로그를 사용하면 평균의
                    단위는 글자당 nat이다. 이 평균의 지수를 perplexity라 하며, loss가 같은 균등 분포의 원소 수와 같다. 균등한 예측의 loss는{" "}
                    <M x="\log 34 = 3.526"/>이고 perplexity는 34이다. 아래에서 측정한 loss 0.989에 해당하는 perplexity는 2.69이다.
                </p>
                <p>
                    학습할 때 step <M x="t"/>의 입력은 글의 실제 글자이며, 모델이 그 글자에 낮은 확률을 부여한 경우에도 마찬가지이다. 이 절차를
                    teacher forcing이라고 한다(Williams &amp; Zipser, 1989). 조건부 확률의 조건은 실제 앞부분이므로 이 절차는 maximum
                    likelihood와 일치한다. 글을 생성할 때의 입력은 모델이 sampling한 글자이다. 이때의 상태는 학습에서 나타난 상태와 다를 수 있고,
                    sequence를 따라 오차가 누적될 수 있다(Bengio et al., 2015). 같은 논문에서 제안한 scheduled sampling은 학습이 진행됨에 따라 실제 입력을
                    모델의 sample로 대체하는 비율을 늘린다. 이 페이지와 LSTM 페이지의 모델은 teacher
                    forcing만 사용한다.
                </p>
            </>}/>

            <h2>Backpropagation Through Time</h2>
            <T en={<p>
                Backpropagation through time (BPTT) is backpropagation applied to the unrolled network (Werbos, 1990). Two facts distinguish it
                from the feedforward case. The state <M x="h_t"/> affects the loss both directly, through <M x="z_t"/>, and through the next
                state. In addition, each weight occurs at every time step, so its derivative is a sum over the steps.
            </p>} ko={<p>
                Backpropagation through time(BPTT)은 unrolling한 신경망에 backpropagation을 적용한 것이다(Werbos, 1990). Feedforward 신경망과
                다른 점은 두 가지이다. 상태 <M x="h_t"/>는 <M x="z_t"/>를 통해 loss에 직접 영향을 주는 동시에 다음 상태를 통해서도 영향을 준다. 또한
                각 weight가 모든 time step에 나타나므로 weight에 대한 미분은 step에 대한 합이다.
            </p>}/>
            <Theorem title="backpropagation through time">
                <Equation x="\begin{aligned} \delta_t &= V^{\top}(p_t - x_{t+1}) + U^{\top} D_{t+1}\, \delta_{t+1}, \qquad \delta_{T+1} = 0 \\ \frac{\partial L}{\partial U} &= \sum_{t=1}^{T} D_t\, \delta_t\, h_{t-1}^{\top}, \qquad \frac{\partial L}{\partial W} = \sum_{t=1}^{T} D_t\, \delta_t\, x_t^{\top}, \qquad \frac{\partial L}{\partial V} = \sum_{t=1}^{T} (p_t - x_{t+1})\, h_t^{\top} \end{aligned}" terms={[
                    ["\\delta_t", t("new term: gradient of the total loss with respect to the hidden state of step t", "새로 추가된 항. 전체 loss의 step t hidden state에 대한 gradient")],
                    ["D_t", t("new term: diagonal matrix with entries 1 − h², the derivative of tanh at step t", "새로 추가된 항. 원소가 1 − h²인 대각행렬. step t에서 tanh의 미분")],
                    ["p_t", t("predicted distribution at step t", "step t의 예측 분포")],
                    ["x_{t+1}", t("one-hot vector of the actual next character", "실제 다음 글자의 one-hot 벡터")],
                    ["h_t", t("hidden state at step t", "step t의 hidden state")],
                    ["U, W, V", t("hidden-to-hidden, input-to-hidden and hidden-to-output weights", "hidden state 사이, 입력에서 hidden state, hidden state에서 출력으로의 weight")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>Let <M x="a_t = W x_t + U h_{t-1} + b"/>, so that <M x="h_t = \tanh(a_t)"/>. Since{" "}
                        <M x="\tanh' = 1 - \tanh^2"/>, <M x="\partial h_t / \partial a_t = \operatorname{diag}(1 - h_t^2) = D_t"/>. The chain
                        rule gives <M x="\partial h_{t+1} / \partial h_t = D_{t+1} U"/>.</li>
                    <li>The direct path from <M x="h_t"/> to the loss is <M x="z_t = V h_t + c"/>. The gradient of the cross-entropy with respect to the scores is{" "}
                        <M x="p_t - x_{t+1}"/>, so this path contributes <M x="V^{\top}(p_t - x_{t+1})"/>.</li>
                    <li>All other paths pass through <M x="h_{t+1}"/>, whose gradient is <M x="\delta_{t+1}"/>. Their contribution is{" "}
                        <M x="(D_{t+1} U)^{\top} \delta_{t+1} = U^{\top} D_{t+1} \delta_{t+1}"/>, since <M x="D_{t+1}"/> is symmetric. The two
                        contributions add up to <M x="\delta_t"/>. After the last step there is no further path, hence <M x="\delta_{T+1} = 0"/>.</li>
                    <li>Treat the copies of <M x="U"/> at different steps as separate variables <M x="U_t"/>. The gradient with respect to{" "}
                        <M x="a_t"/> is <M x="D_t \delta_t"/>, and the backpropagation theorem gives{" "}
                        <M x="\partial L / \partial U_t = D_t \delta_t h_{t-1}^{\top}"/>. All copies are equal to <M x="U"/>, so the chain rule
                        sums these terms. The same argument applies to <M x="W"/>, with input <M x="x_t"/>, and to <M x="V"/>.</li>
                </ol>} ko={<ol>
                    <li><M x="a_t = W x_t + U h_{t-1} + b"/>라 하면 <M x="h_t = \tanh(a_t)"/>이다. <M x="\tanh' = 1 - \tanh^2"/>이므로{" "}
                        <M x="\partial h_t / \partial a_t = \operatorname{diag}(1 - h_t^2) = D_t"/>이다. Chain rule에 의해{" "}
                        <M x="\partial h_{t+1} / \partial h_t = D_{t+1} U"/>이다.</li>
                    <li><M x="h_t"/>에서 loss로 가는 직접 경로는 <M x="z_t = V h_t + c"/>이다. Score에 대한 cross-entropy의 gradient는{" "}
                        <M x="p_t - x_{t+1}"/>이므로 이 경로의 기여는 <M x="V^{\top}(p_t - x_{t+1})"/>이다.</li>
                    <li>나머지 경로는 모두 <M x="h_{t+1}"/>을 지나며, 그 gradient는 <M x="\delta_{t+1}"/>이다. <M x="D_{t+1}"/>이 대칭이므로
                        기여는 <M x="(D_{t+1} U)^{\top} \delta_{t+1} = U^{\top} D_{t+1} \delta_{t+1}"/>이다. 두 기여의 합이{" "}
                        <M x="\delta_t"/>이다. 마지막 step 이후에는 경로가 없으므로 <M x="\delta_{T+1} = 0"/>이다.</li>
                    <li>각 step에 나타나는 <M x="U"/>를 서로 다른 변수 <M x="U_t"/>로 취급하자. <M x="a_t"/>에 대한 gradient는{" "}
                        <M x="D_t \delta_t"/>이고, backpropagation 정리에 의해{" "}
                        <M x="\partial L / \partial U_t = D_t \delta_t h_{t-1}^{\top}"/>이다. 모든 <M x="U_t"/>가 <M x="U"/>와 같으므로 chain
                        rule은 이 항들을 더한다. 입력이 <M x="x_t"/>인 <M x="W"/>와 <M x="V"/>에도 같은 논증을 적용한다.</li>
                </ol>}/>
            </Proof>
            <Example title={t("three steps of a scalar RNN", "스칼라 RNN의 세 step")}>
                <T en={<>
                    <p>
                        Let <M x="h_t = \tanh(w x_t + u h_{t-1})"/> with <M x="w = 1"/>, <M x="u = 0.5"/>, inputs <M x="(1, 0, 0)"/>, and the
                        loss <M x="L = \tfrac{1}{2}(h_3 - 1)^2"/> at the last step only. The network has to retain the input of the first step
                        for two further steps. The squared error is used to keep the output layer out of the computation.
                    </p>
                </>} ko={<>
                    <p>
                        <M x="h_t = \tanh(w x_t + u h_{t-1})"/>에서 <M x="w = 1"/>, <M x="u = 0.5"/>, 입력은 <M x="(1, 0, 0)"/>이고, loss는
                        마지막 step에만 <M x="L = \tfrac{1}{2}(h_3 - 1)^2"/>로 주어진다고 하자. 첫 step의 입력을 이후 두 step 동안 유지해야 하는
                        문제이다. Output layer의 계산을 생략하기 위해 squared error를 사용한다.
                    </p>
                </>}/>
                <table>
                    <caption>{t("Forward and backward quantities. The backward columns are computed upwards from t = 3.", "Forward와 backward에서 계산하는 값. Backward의 값은 t = 3에서 위로 올라가며 계산한다.")}</caption>
                    <thead><tr><th><M x="t"/></th><th><M x="w x_t + u h_{t-1}"/></th><th><M x="h_t"/></th><th><M x="D_t = 1 - h_t^2"/></th><th><M x="\delta_t"/></th><th><M x="D_t \delta_t h_{t-1}"/></th></tr></thead>
                    <tbody>
                        <tr><td>1</td><td>1.0000</td><td>0.7616</td><td>0.4200</td><td>−0.1722</td><td>0</td></tr>
                        <tr><td>2</td><td>0.3808</td><td>0.3634</td><td>0.8679</td><td>−0.3969</td><td>−0.2624</td></tr>
                        <tr><td>3</td><td>0.1817</td><td>0.1797</td><td>0.9677</td><td>−0.8203</td><td>−0.2885</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    The backward pass starts with <M x="\delta_3 = h_3 - 1 = -0.8203"/>. Then{" "}
                    <M x="\delta_2 = u D_3 \delta_3 = 0.5 \times 0.9677 \times (-0.8203) = -0.3969"/> and{" "}
                    <M x="\delta_1 = u D_2 \delta_2 = 0.5 \times 0.8679 \times (-0.3969) = -0.1722"/>. The sum of the last column is{" "}
                    <M x="\partial L / \partial u = -0.5508"/>. For the input weight only <M x="x_1"/> is nonzero, so{" "}
                    <M x="\partial L / \partial w = D_1 \delta_1 x_1 = 0.4200 \times (-0.1722) = -0.0723"/>. The gradient with respect to the
                    state decreased by a factor of 4.8 over two steps, of which <M x="1/u^2 = 4"/> is due to the weight and the rest to tanh.
                </p>} ko={<p>
                    Backward pass는 <M x="\delta_3 = h_3 - 1 = -0.8203"/>에서 시작한다. 이어서{" "}
                    <M x="\delta_2 = u D_3 \delta_3 = 0.5 \times 0.9677 \times (-0.8203) = -0.3969"/>,{" "}
                    <M x="\delta_1 = u D_2 \delta_2 = 0.5 \times 0.8679 \times (-0.3969) = -0.1722"/>이다. 마지막 열의 합이{" "}
                    <M x="\partial L / \partial u = -0.5508"/>이다. 입력 weight에 대해서는 <M x="x_1"/>만 0이 아니므로{" "}
                    <M x="\partial L / \partial w = D_1 \delta_1 x_1 = 0.4200 \times (-0.1722) = -0.0723"/>이다. 상태에 대한 gradient는 두 step
                    동안 4.8분의 1로 감소했다. 이 가운데 <M x="1/u^2 = 4"/>는 weight에 의한 것이고 나머지는 tanh에 의한 것이다.
                </p>}/>
            </Example>

            <h2>{t("Vanishing and Exploding Gradients", "Vanishing gradient와 exploding gradient")}</h2>
            <T en={<p>
                The example shows one factor per step. In general, applying the recursion to the loss of a single step <M x="T"/> gives a product of Jacobians:
            </p>} ko={<p>
                위 예제에서는 step마다 인자가 하나씩 곱해졌다. 일반적으로 한 step <M x="T"/>의 loss에 점화식을 반복해서 적용하면 Jacobian의 곱이
                나온다.
            </p>}/>
            <Equation x="\frac{\partial L_T}{\partial h_t} = \left( \prod_{s=t+1}^{T} D_s U \right)^{\!\top} \frac{\partial L_T}{\partial h_T}, \qquad D_s = \operatorname{diag}(1 - h_s^2)" terms={[
                ["L_T", t("loss at step T", "step T의 loss")],
                ["h_t", t("hidden state at step t < T", "step t < T의 hidden state")],
                ["\\prod", t("ordered matrix product, later steps on the left", "순서가 있는 행렬곱. 나중 step이 왼쪽에 온다")],
                ["D_s", t("diagonal Jacobian of tanh, with entries in (0, 1]", "tanh의 대각 Jacobian. 원소는 (0, 1]에 속한다")],
                ["U", t("hidden-to-hidden weights", "hidden state 사이의 weight")],
            ]}/>
            <Theorem title={t("bound on the gradient over time", "시간에 따른 gradient의 상한")}>
                <T en={<p>
                    Let <M x="\sigma"/> be the largest singular value of <M x="U"/> and let <M x="\gamma \le 1"/> be the largest entry of{" "}
                    <M x="D_{t+1}, \dots, D_T"/>. Then
                </p>} ko={<p>
                    <M x="\sigma"/>를 <M x="U"/>의 최대 singular value, <M x="\gamma \le 1"/>을 <M x="D_{t+1}, \dots, D_T"/>의 최대 원소라
                    하자. 그러면 다음이 성립한다.
                </p>}/>
                <Equation x="\left\lVert \frac{\partial L_T}{\partial h_t} \right\rVert \le (\gamma \sigma)^{T-t} \left\lVert \frac{\partial L_T}{\partial h_T} \right\rVert \le \sigma^{\,T-t} \left\lVert \frac{\partial L_T}{\partial h_T} \right\rVert" terms={[
                    ["\\sigma", t("largest singular value of U", "U의 최대 singular value")],
                    ["\\gamma", t("largest derivative of tanh that occurs between the two steps", "두 step 사이에 나타나는 tanh 미분의 최댓값")],
                    ["T - t", t("distance between the state and the loss, in steps", "hidden state와 loss 사이의 거리(step 수)")],
                    ["\\lVert \\cdot \\rVert", t("Euclidean norm", "Euclidean norm")],
                    ["L_T,\\, h_t", t("loss at step T and hidden state at step t", "step T의 loss와 step t의 hidden state")],
                ]}/>
                <T en={<p>
                    Consequently, <M x="\sigma < 1"/> is sufficient for the gradient to vanish at least exponentially, and <M x="\sigma > 1"/> is
                    necessary for its norm to grow exponentially.
                </p>} ko={<p>
                    따라서 <M x="\sigma < 1"/>은 gradient가 지수적으로 또는 그보다 빠르게 감소하기 위한 충분조건이고, <M x="\sigma > 1"/>은 gradient의
                    norm이 지수적으로 증가하기 위한 필요조건이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        The spectral norm <M x="\lVert A \rVert = \max_{v \ne 0} \lVert Av \rVert / \lVert v \rVert"/> equals the largest singular
                        value of <M x="A"/>, is the same for <M x="A"/> and <M x="A^{\top}"/>, and satisfies{" "}
                        <M x="\lVert AB \rVert \le \lVert A \rVert \lVert B \rVert"/>, because{" "}
                        <M x="\lVert ABv \rVert \le \lVert A \rVert \lVert Bv \rVert \le \lVert A \rVert \lVert B \rVert \lVert v \rVert"/>.
                    </p>
                    <p>
                        For a diagonal matrix it is the largest absolute entry, so <M x="\lVert D_s \rVert \le \gamma"/>. Each factor therefore
                        satisfies <M x="\lVert D_s U \rVert \le \gamma\sigma"/>, and the product of <M x="T - t"/> factors has norm at most{" "}
                        <M x="(\gamma\sigma)^{T-t}"/>. The second inequality uses <M x="\gamma \le 1"/>, which holds since{" "}
                        <M x="1 - h^2 \le 1"/>. If <M x="\sigma \le 1"/>, the bound does not grow with <M x="T - t"/>, which proves the last
                        statement.
                    </p>
                </>} ko={<>
                    <p>
                        Spectral norm <M x="\lVert A \rVert = \max_{v \ne 0} \lVert Av \rVert / \lVert v \rVert"/>는 <M x="A"/>의 최대
                        singular value와 같고, <M x="A"/>와 <M x="A^{\top}"/>에서 값이 같다. 또한{" "}
                        <M x="\lVert ABv \rVert \le \lVert A \rVert \lVert Bv \rVert \le \lVert A \rVert \lVert B \rVert \lVert v \rVert"/>이므로{" "}
                        <M x="\lVert AB \rVert \le \lVert A \rVert \lVert B \rVert"/>이다.
                    </p>
                    <p>
                        대각행렬의 spectral norm은 원소의 절댓값 중 최댓값이므로 <M x="\lVert D_s \rVert \le \gamma"/>이다. 따라서 각 인자는{" "}
                        <M x="\lVert D_s U \rVert \le \gamma\sigma"/>를 만족하고, <M x="T - t"/>개 인자의 곱의 norm은{" "}
                        <M x="(\gamma\sigma)^{T-t}"/> 이하이다. 두 번째 부등식은 <M x="1 - h^2 \le 1"/>에서 나오는 <M x="\gamma \le 1"/>을
                        사용한 것이다. <M x="\sigma \le 1"/>이면 상한이 <M x="T - t"/>에 따라 증가하지 않으므로 마지막 주장이 성립한다.
                    </p>
                </>}/>
            </Proof>
            <T en={<>
                <p>
                    Pascanu et al. (2013) state the corresponding conditions with the largest eigenvalue of <M x="U"/>. The bound for a finite number of steps
                    requires the largest singular value, which is at least as large as the modulus of every eigenvalue. Neither condition is tight. The factors{" "}
                    <M x="D_s"/> contract as soon as units saturate, so gradients can vanish with <M x="\sigma > 1"/>.
                </p>
                <p>
                    The trained model on this page is such a case. Its matrix <M x="U"/> has the largest singular value 5.62, and the mean of{" "}
                    <M x="1 - h_t^2"/> over 10,000 held-out characters and all 256 components is 0.39. The bound permits growth by a factor
                    of <M x="5.62^{10} \approx 3 \times 10^{7}"/> over 10 steps, whereas the measured median, reported below, is a decrease to 0.12.
                </p>
                <p>
                    Growth does occur when the units do not saturate. In the scalar RNN with <M x="u = 1.5"/>, zero input and{" "}
                    <M x="h_0 = 0"/>, all states are 0 and every factor equals <M x="1.5"/>, so{" "}
                    <M x="\partial h_{20} / \partial h_0 = 1.5^{20} \approx 3325"/>. A small change of <M x="h_0"/> is amplified until the state
                    approaches one of the two fixed points <M x="\pm 0.859"/>, and the sign of the change determines which one. The loss is therefore almost
                    discontinuous in the parameters, and a gradient step computed there can be far too large.
                </p>
                <p>
                    The consequence of vanishing gradients follows from the formula for <M x="\partial L / \partial U"/>. The gradient of the
                    weights is a sum over time steps and does not itself vanish. The terms from distant steps are, however, negligible compared with those from recent steps,
                    so the update hardly reflects long-term dependencies. Bengio et al. (1994) show that this is not only a matter of
                    parameter choice: there is a trade-off between storing information robustly over long periods and learning efficiently by gradient descent.
                </p>
            </>} ko={<>
                <p>
                    Pascanu et al.(2013)은 대응하는 조건을 <M x="U"/>의 최대 eigenvalue로 기술했다. 유한한 step에 대한 상한에는 최대 singular
                    value가 필요하며, 이 값은 모든 eigenvalue의 절댓값 이상이다. 두 조건 모두 tight하지 않다. Unit이 saturation되면{" "}
                    <M x="D_s"/>가 gradient를 줄이므로 <M x="\sigma > 1"/>이어도 vanishing gradient가 생길 수 있다.
                </p>
                <p>
                    이 페이지에서 학습한 모델이 그러한 경우이다. <M x="U"/>의 최대 singular value는 5.62이고, 학습에 사용하지 않은 글자 10,000개와
                    256개 성분 전체에 대한 <M x="1 - h_t^2"/>의 평균은 0.39이다. 상한은 10 step 동안{" "}
                    <M x="5.62^{10} \approx 3 \times 10^{7}"/>배의 증가를 허용하지만, 아래에 보고한 측정값의 중앙값은 0.12배로 감소한 것이다.
                </p>
                <p>
                    Unit이 saturation되지 않으면 실제로 증가할 수 있다. <M x="u = 1.5"/>이고 입력이 0이며 <M x="h_0 = 0"/>인 스칼라 RNN에서는
                    모든 상태가 0이고 모든 인자가 <M x="1.5"/>이므로 <M x="\partial h_{20} / \partial h_0 = 1.5^{20} \approx 3325"/>이다.{" "}
                    <M x="h_0"/>의 작은 변화는 상태가 두 고정점 <M x="\pm 0.859"/> 중 하나에 가까워질 때까지 증폭되며, 변화의 부호가 어느
                    고정점인지를 정한다. 따라서 loss는 파라미터에 대해 거의 불연속이고, 이 위치에서 계산한 gradient step은 지나치게 클 수 있다.
                </p>
                <p>
                    Vanishing gradient의 결과는 <M x="\partial L / \partial U"/>의 식에서 알 수 있다. Weight의 gradient는 time step에 대한 합이므로 그
                    자체가 0이 되지는 않는다. 그러나 먼 step에서 온 항은 가까운 step에서 온 항에 비해 무시할 만큼 작으므로, 갱신에 long-term
                    dependency가 거의 반영되지 않는다. Bengio et al.(1994)은 이것이 파라미터 선택만의 문제가 아님을 보였다. 정보를 오랫동안 안정적으로
                    저장하는 것과 gradient descent로 효율적으로 학습하는 것 사이에는 trade-off가 있다.
                </p>
            </>}/>

            <h2>{t("Gradient Clipping and Truncated BPTT", "Gradient clipping과 truncated BPTT")}</h2>
            <T en={<p>
                Exploding gradients are controlled by rescaling the gradient of all parameters when its norm exceeds a threshold (Pascanu et al., 2013):
            </p>} ko={<p>
                Exploding gradient는 모든 파라미터에 대한 gradient의 norm이 threshold를 넘을 때 크기를 조정하여 막는다(Pascanu et al., 2013).
            </p>}/>
            <Equation x="\hat g = \min\!\left(1, \frac{\kappa}{\lVert g \rVert}\right) g" terms={[
                ["g", t("gradient with respect to all parameters, as one vector", "모든 파라미터에 대한 gradient를 하나로 이은 벡터")],
                ["\\hat g", t("gradient passed to the optimizer", "optimizer에 전달하는 gradient")],
                ["\\kappa", t("new term: threshold, 1.0 for the model on this page", "새로 추가된 항. threshold. 이 페이지의 모델에서는 1.0")],
                ["\\lVert g \\rVert", t("Euclidean norm of the gradient", "gradient의 Euclidean norm")],
            ]}/>
            <T en={<>
                <p>
                    The direction is unchanged and <M x="\lVert \hat g \rVert \le \kappa"/>, so a gradient descent step is never longer than{" "}
                    <M x="\eta\kappa"/>. With Adam the step is normalized anyway, and clipping prevents a single large gradient from dominating the moving averages for many steps.
                    A threshold can be selected from the average gradient norm over many updates. Clipping does not affect vanishing gradients: rescaling multiplies the terms from near and distant steps by the same factor
                    and leaves their ratio unchanged.
                </p>
                <p>
                    BPTT must store all states of the sequence, and its cost per update grows with the length. Truncated BPTT (Williams &amp; Peng,
                    1990) propagates the gradient over at most <M x="k"/> steps, which bounds memory and time but drops all terms from greater distances. The
                    truncated gradient is therefore biased. In the scalar example, truncation after two steps retains the terms of{" "}
                    <M x="t = 3"/> and <M x="t = 2"/>. The gradient of the input weight then becomes 0 instead of <M x="-0.0723"/>,
                    since the only nonzero input occurred at <M x="t = 1"/>. The state may still carry older information forward, but the
                    network receives no signal to store it.
                </p>
                <p>
                    The models of this page and of the LSTM page are trained on random windows of 160 characters that start from <M x="h_0 = 0"/>. No dependency longer
                    than 160 characters can be learned from such windows. This length is not restrictive for the RNN, since its measured gradient is below{" "}
                    <M x="10^{-4}"/> of its value at the last step at a distance of 80 characters.
                </p>
            </>} ko={<>
                <p>
                    방향은 변하지 않고 <M x="\lVert \hat g \rVert \le \kappa"/>이므로 gradient descent의 step은 <M x="\eta\kappa"/>보다 길어지지
                    않는다. Adam은 step을 정규화하므로, 이 경우 clipping은 한 번의 큰 gradient가 여러 step 동안 moving average를 지배하는 것을 막는다.
                    Threshold는 여러 번의 갱신에서 구한 평균 gradient norm을 참고하여 정할 수 있다. Clipping은 vanishing gradient에는 영향을 주지
                    않는다. 가까운 step의 항과 먼 step의 항에 같은 인자가 곱해지므로 둘의 비율이 변하지 않기 때문이다.
                </p>
                <p>
                    BPTT는 sequence의 모든 상태를 저장해야 하며, 갱신당 계산량이 길이에 비례하여 증가한다. Truncated BPTT(Williams &amp; Peng,
                    1990)는 gradient를 최대 <M x="k"/> step까지만 전파한다. 메모리와 계산 시간은 제한되지만 더 먼 거리의 항이 모두 제거되므로
                    gradient에 bias가 생긴다. 스칼라 예제에서 두 step 뒤에 자르면 <M x="t = 3"/>과 <M x="t = 2"/>의 항만 남는다. 0이 아닌 입력은{" "}
                    <M x="t = 1"/>에만 있으므로 입력 weight의 gradient는 <M x="-0.0723"/>이 아니라 0이 된다. 상태가 더 오래된 정보를 전달할 수는
                    있지만, 신경망은 그 정보를 저장하도록 하는 신호를 받지 못한다.
                </p>
                <p>
                    이 페이지와 LSTM 페이지의 모델은 <M x="h_0 = 0"/>에서 시작하는 길이 160의 무작위 구간으로 학습했다. 이러한 구간에서는 160글자보다 긴
                    dependency를 학습할 수 없다. 측정한 gradient가 80글자 거리에서 마지막 step 값의 <M x="10^{-4}"/>배보다 작으므로, RNN에서는 이 길이가
                    실질적인 제한이 되지 않는다.
                </p>
            </>}/>

            <h2>Sampling</h2>
            <T en={<p>Text is generated by sampling a character, appending it to the input, and repeating. The sampling distribution is</p>}
               ko={<p>글자를 하나 sampling하여 입력에 덧붙이는 과정을 반복하면 글이 생성된다. Sampling에 사용하는 분포는 다음과 같다.</p>}/>
            <Equation x="p_k = \frac{e^{z_k / \tau}}{\sum_j e^{z_j / \tau}}" terms={[
                ["p_k", t("probability of character k", "글자 k의 확률")],
                ["z_k", t("score of character k", "글자 k의 score")],
                ["\\tau", t("temperature. As it tends to 0 the distribution concentrates on the highest score, and as it grows the distribution approaches uniform", "temperature. 0에 가까워지면 분포가 최대 score에 집중되고, 커지면 균등 분포에 가까워진다")],
                ["j", t("summation index over the 34 characters", "글자 34개에 대한 합의 index")],
            ]}/>
            <T en={<p>
                Both limits follow from the ratio of two probabilities, <M x="p_i / p_j = e^{(z_i - z_j)/\tau}"/>. For <M x="z_i > z_j"/> it tends
                to infinity as <M x="\tau \to 0"/> and to 1 as <M x="\tau \to \infty"/>. The value <M x="\tau = 1"/> samples from the distribution that was trained. A
                lower temperature reduces the frequency of improbable characters, which can lead the state away from those seen in training, at the
                cost of less varied text.
            </p>} ko={<p>
                두 극한은 확률의 비 <M x="p_i / p_j = e^{(z_i - z_j)/\tau}"/>에서 나온다. <M x="z_i > z_j"/>이면 이 비는{" "}
                <M x="\tau \to 0"/>일 때 무한대로 발산하고 <M x="\tau \to \infty"/>일 때 1에 수렴한다. <M x="\tau = 1"/>이면 학습한 분포에서
                그대로 sampling한다. Temperature를 낮추면 확률이 작은 글자가 덜 나온다. 이러한 글자는 상태를 학습에서 나타나지 않은 영역으로 옮길 수
                있으므로 오차의 누적이 줄어들지만, 생성되는 글의 다양성도 줄어든다.
            </p>}/>

            <Algorithm code={`def loss_and_gradients(x₁, …, x_{T+1}):
    for t in 1, …, T:
        h_t ← tanh(W x_t + U h_{t−1} + b)         # 1
        p_t ← softmax(V h_t + c)
    δ ← 0
    for t in T, …, 1:
        δ ← δ + Vᵀ (p_t − x_{t+1})                # 2
        add D_t δ h_{t−1}ᵀ, D_t δ x_tᵀ, D_t δ to dU, dW, db
        add (p_t − x_{t+1}) h_tᵀ, p_t − x_{t+1} to dV, dc
        δ ← Uᵀ D_t δ                              # 3
    return −Σ_t log p_t[x_{t+1}], gradients       # 4

def generate(prompt, n, τ):
    h ← 0
    for x in prompt:
        h ← tanh(W x + U h + b)                   # 5
    for i in 1, …, n:
        p ← softmax((V h + c) / τ)                # 6
        x ← sample from p                         # 7
        output x
        h ← tanh(W x + U h + b)                   # 8`} steps={[
                {
                    en: <>Every h<sub>t</sub> and p<sub>t</sub> is stored for the backward pass. The memory is proportional to T.</>,
                    ko: <>Backward pass를 위해 모든 h<sub>t</sub>와 p<sub>t</sub>를 저장한다. 메모리는 T에 비례한다.</>,
                },
                {
                    en: <>At this point δ is the gradient of the loss with respect to h<sub>t</sub>, including all later steps.</>,
                    ko: <>이 시점의 δ는 이후의 모든 step을 포함한, h<sub>t</sub>에 대한 loss의 gradient이다.</>,
                },
                {
                    en: "The gradient moves one step back in time. This line produces the product of Jacobians analyzed above.",
                    ko: "Gradient를 한 step 이전으로 전파한다. 위에서 분석한 Jacobian의 곱이 여기에서 생긴다.",
                },
                {
                    en: "The gradients are divided by T, clipped and passed to Adam.",
                    ko: "Gradient를 T로 나누고 clipping한 뒤 Adam에 전달한다.",
                },
                {
                    en: "The hidden state reads the prompt one character at a time. Since x is a one-hot vector, W x is a column of W.",
                    ko: "Hidden state가 prompt를 한 글자씩 읽는다. x가 one-hot vector이므로 W x는 W의 한 열이다.",
                },
                {
                    en: "The logits are divided by the temperature before the softmax.",
                    ko: "Softmax 전에 logit을 temperature로 나눈다.",
                },
                {
                    en: "The next character is drawn from the predicted distribution.",
                    ko: "예측한 분포에서 다음 글자를 뽑는다.",
                },
                {
                    en: "The sampled character is the next input. The cost of one step does not depend on the length of the text.",
                    ko: "뽑은 글자가 다음 입력이 된다. Step 하나의 계산량은 글의 길이와 무관하다.",
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the layers of the network at one time step. The chart shows the norm of the gradient of the
                loss with respect to the hidden state at different time steps (Cooijmans et al., 2017), as the ratio{" "}
                <M x="\lVert \partial L_T / \partial h_t \rVert \,/\, \lVert \partial L_T / \partial h_T \rVert"/>. The loss is{" "}
                <M x="L_T = -\log p"/>, where <M x="p"/> is the probability of the most likely next character. The vertical axis is logarithmic, so
                exponential decay appears as a straight line.
            </p>} ko={<p>
                그림 1은 한 time step에서의 layer 구조이다. 그래프는 loss의 hidden state에 대한 gradient의 norm을 time step별로
                나타내며(Cooijmans et al., 2017), 값은 비율{" "}
                <M x="\lVert \partial L_T / \partial h_t \rVert \,/\, \lVert \partial L_T / \partial h_T \rVert"/>이다. Loss는{" "}
                <M x="L_T = -\log p"/>이고, <M x="p"/>는 확률이 가장 높은 다음 글자의 확률이다. 세로축이 로그 척도이므로 지수적 감소는 직선으로
                나타난다.
            </p>}/>
            <SequenceLab kind="rnn"/>
            <T en={<p>
                Over 100 random windows of 100 characters from held-out text, with the actual next character as the target, the
                median of this ratio at distances 10, 20 and 40 was 0.12, 0.021 and 0.0005. Between distances 20 and 40 this corresponds to a factor of 0.83 per step. The loss on held-out text was
                0.989 nats per character.
            </p>} ko={<p>
                학습에 사용하지 않은 글에서 길이 100의 구간 100개를 무작위로 추출하고 실제 다음 글자를 target으로 측정한 결과, 이 비율의 중앙값은 거리
                10, 20, 40에서 각각 0.12, 0.021, 0.0005였다. 거리 20과 40 사이에서 step당 약 0.83배에 해당한다. 같은 글에서의 loss는 글자당 0.989
                nat이다.
            </p>}/>

            <h2>{t("Bidirectional and Deep RNNs", "Bidirectional RNN과 deep RNN")}</h2>
            <T en={<p>
                The hidden state <M x="h_t"/> summarizes only the inputs up to step <M x="t"/>. If the whole sequence is available before
                any output is required, a second RNN can read it in the reverse direction (Schuster &amp; Paliwal, 1997). Independently of the direction, the states of one recurrent
                layer can serve as the inputs of another (Graves et al., 2013):
            </p>} ko={<p>
                Hidden state <M x="h_t"/>는 step <M x="t"/>까지의 입력만 요약한다. 출력을 계산하기 전에 sequence 전체를 사용할 수 있으면 두 번째
                RNN이 반대 방향으로 sequence를 읽게 할 수 있다(Schuster &amp; Paliwal, 1997). 이와 별개로, 한 recurrent layer의 상태를 다음
                recurrent layer의 입력으로 사용할 수 있다(Graves et al., 2013).
            </p>}/>
            <Equation x="\begin{aligned} \text{bidirectional:} \quad & \overrightarrow{h}_t = \tanh\big(\overrightarrow{W} x_t + \overrightarrow{U}\, \overrightarrow{h}_{t-1} + \overrightarrow{b}\big), \quad \overleftarrow{h}_t = \tanh\big(\overleftarrow{W} x_t + \overleftarrow{U}\, \overleftarrow{h}_{t+1} + \overleftarrow{b}\big) \\ & z_t = V \begin{bmatrix} \overrightarrow{h}_t \\ \overleftarrow{h}_t \end{bmatrix} + c \\ \text{deep:} \quad & h_t^{(l)} = \tanh\big(W^{(l)} h_t^{(l-1)} + U^{(l)} h_{t-1}^{(l)} + b^{(l)}\big), \quad h_t^{(0)} = x_t \end{aligned}" terms={[
                ["\\overrightarrow{h}_t, \\overleftarrow{h}_t", t("new terms: states that summarize the inputs up to step t and from step t on, with separate parameters", "새로 추가된 항. 각각 step t까지의 입력과 step t 이후의 입력을 요약하는 상태. 파라미터는 서로 다르다")],
                ["h_t^{(l)}", t("new term: state of layer l at step t", "새로 추가된 항. step t에서 l번째 layer의 상태")],
                ["x_t", t("input at step t", "step t의 입력")],
                ["z_t", t("output at step t", "step t의 출력")],
                ["W, U, V, b, c", t("weights and biases of the respective direction or layer", "각 방향 또는 layer의 weight와 bias")],
            ]}/>
            <T en={<p>
                A bidirectional RNN is suited to tasks such as labeling every element of a recorded sequence. It cannot be used as the language model of
                this page, because <M x="\overleftarrow{h}_t"/> contains <M x="x_{t+1}"/>, the character to be predicted. It also cannot
                be used for control from streaming sensor data without a delay. In a deep RNN the gradient passes through both the layers and the time
                steps, and the analysis of this page applies to the recurrence of each layer.
            </p>} ko={<p>
                Bidirectional RNN은 기록된 sequence의 모든 원소에 label을 부여하는 문제에 적합하다. <M x="\overleftarrow{h}_t"/>에 예측할 글자인{" "}
                <M x="x_{t+1}"/>이 포함되므로 이 페이지의 language model로는 사용할 수 없다. 실시간으로 들어오는 센서 데이터로 제어할 때도 지연 없이는
                사용할 수 없다. Deep RNN에서는 gradient가 layer와 time step을 모두 통과하며, 각 layer의 recurrence에 이 페이지의 분석이 적용된다.
            </p>}/>

            <h2>{t("Computational Cost", "계산 비용")}</h2>
            <T en={<p>
                For hidden dimension <M x="n"/>, one step requires <M x="O(n^2)"/> operations, and inference requires <M x="O(n)"/> memory for
                the state regardless of the sequence length. Training on <M x="T"/> steps requires <M x="O(Tn^2)"/> operations and{" "}
                <M x="O(Tn)"/> memory. Since <M x="h_t"/> depends on <M x="h_{t-1}"/>, computation cannot be parallelized
                over time steps. Only the sequences of a batch and the operations within a step are computed in parallel.
            </p>} ko={<p>
                Hidden state의 차원이 <M x="n"/>일 때 한 step의 연산량은 <M x="O(n^2)"/>이다. 추론 시 상태에 필요한 메모리는 sequence의 길이와
                무관하게 <M x="O(n)"/>이다. <M x="T"/> step을 학습하는 데는 <M x="O(Tn^2)"/>의 연산과 <M x="O(Tn)"/>의 메모리가 필요하다.{" "}
                <M x="h_t"/>가 <M x="h_{t-1}"/>에 의존하므로 time step에 대한 병렬 계산은 불가능하다. 병렬로 계산할 수 있는 것은 batch에 있는
                여러 sequence와 한 step 안의 연산뿐이다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                The hidden state is rewritten completely at every step. To keep a value unchanged, <M x="U"/> and tanh together would have to act as the identity on it,
                while the same matrix also has to process new inputs. The LSTM on the next page adds a state that is preserved by default and changed by learned gates. Two further restrictions remain
                with the LSTM: the prefix is compressed into a vector of fixed dimension, and the steps are computed in order.
            </p>} ko={<p>
                Hidden state는 매 step 전체가 새로 계산된다. 어떤 값을 그대로 유지하려면 <M x="U"/>와 tanh의 합성이 그 값에 대해 항등 함수가 되어야
                하지만, 같은 행렬이 새 입력도 처리해야 한다. 다음 페이지의 LSTM은 덧셈으로 갱신되어 값을 유지할 수 있는 상태를 추가하고, 학습되는 gate로 그
                변화를 조절한다. 앞부분 전체가 고정된 차원의 벡터로 압축된다는 점과 step을 순서대로 계산해야 한다는 점은 LSTM에서도 그대로 남는다.
            </p>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/sequence/rnn.py", code: python}, {path: "document/src/engine/rnn.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>R. J. Williams, D. Zipser, <a href="https://doi.org/10.1162/neco.1989.1.2.270">A Learning Algorithm for Continually Running Fully Recurrent Neural Networks</a>, Neural Computation, 1989.</li>
                <li>J. L. Elman, <a href="https://doi.org/10.1207/s15516709cog1402_1">Finding Structure in Time</a>, Cognitive Science, 1990.</li>
                <li>P. J. Werbos, <a href="https://doi.org/10.1109/5.58337">Backpropagation through time: what it does and how to do it</a>, Proceedings of the IEEE, 1990.</li>
                <li>R. J. Williams, J. Peng, <a href="https://doi.org/10.1162/neco.1990.2.4.490">An Efficient Gradient-Based Algorithm for On-Line Training of Recurrent Network Trajectories</a>, Neural Computation, 1990.</li>
                <li>Y. Bengio, P. Simard, P. Frasconi, <a href="https://doi.org/10.1109/72.279181">Learning long-term dependencies with gradient descent is difficult</a>, IEEE Transactions on Neural Networks, 1994.</li>
                <li>M. Schuster, K. K. Paliwal, <a href="https://doi.org/10.1109/78.650093">Bidirectional recurrent neural networks</a>, IEEE Transactions on Signal Processing, 1997.</li>
                <li>A. Graves, A. Mohamed, G. Hinton, <a href="https://arxiv.org/abs/1303.5778">Speech Recognition with Deep Recurrent Neural Networks</a>, 2013.</li>
                <li>R. Pascanu, T. Mikolov, Y. Bengio, <a href="https://arxiv.org/abs/1211.5063">On the difficulty of training Recurrent Neural Networks</a>, ICML 2013.</li>
                <li>S. Bengio, O. Vinyals, N. Jaitly, N. Shazeer, <a href="https://arxiv.org/abs/1506.03099">Scheduled Sampling for Sequence Prediction with Recurrent Neural Networks</a>, 2015.</li>
                <li>T. Cooijmans, N. Ballas, C. Laurent, Ç. Gülçehre, A. Courville, <a href="https://arxiv.org/abs/1603.09025">Recurrent Batch Normalization</a>, ICLR 2017.</li>
                <li>R. Eldan, Y. Li, <a href="https://arxiv.org/abs/2305.07759">TinyStories: How Small Can Language Models Be and Still Speak Coherent English?</a>, 2023.</li>
            </ul>
        </>
    )
}

export default Rnn
