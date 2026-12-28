import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import MlpLab from "../views/MlpLab"
import approximation from "../../../python/ai/foundations/approximation.py?raw"
import python from "../../../python/ai/foundations/mlp.py?raw"
import typescript from "../engine/mlp.ts?raw"

const Mlp = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A multilayer perceptron (MLP) is a composition of affine maps and scalar nonlinear functions. Its hidden layers compute features of the input whose parameters are learned together with the final linear model. This page
                defines the neuron and the layer, solves XOR by hand, proves how many linear pieces a network of rectified linear units can have, proves that one hidden layer can approximate every continuous function of one variable, and constructs a function for which depth
                reduces the number of units exponentially.
            </p>} ko={<p>
                Multilayer perceptron(MLP)은 affine 변환과 스칼라 비선형 함수의 합성이다. Hidden layer는 입력의 feature를 계산하며, 그 파라미터는 마지막 linear model과 함께 학습된다. 이 페이지에서는 neuron과 layer를 정의하고 XOR을 푸는 신경망을 직접
                구성한다. 이어서 ReLU 신경망이 가질 수 있는 선형 조각의 수를 구하고, hidden layer 하나로 일변수 연속함수를 모두 근사할 수 있음을 증명하며, layer를 늘리면 필요한 unit의 수가 지수적으로 줄어드는 함수를 구성한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                The page <PageLink slug="linear-models"/> showed that a linear model on fixed features <M x="\phi(x)"/> has a convex objective, but that the features must be known in advance. The features are now given parameters as well. Sought is a
                family of functions <M x="f_\theta : \mathbb{R}^d \to \mathbb{R}^K"/> that can approximate every continuous function on a bounded set, whose parameters can be found by gradient descent, and whose size does not have to be
                enumerated in advance like the set of all monomials.
            </p>} ko={<p>
                <PageLink slug="linear-models"/> 페이지에서 보았듯이, 고정된 feature <M x="\phi(x)"/>에 대한 linear model의 목적함수는 convex이지만 feature를 미리 정해야 한다. 이제 feature에도 파라미터를 둔다. 구하려는 것은 함수의 집합{" "}
                <M x="f_\theta : \mathbb{R}^d \to \mathbb{R}^K"/>이다. 이 집합은 유계 집합 위의 모든 연속함수를 근사할 수 있어야 하고, 파라미터를 gradient descent로 구할 수 있어야 하며, 모든 단항식을 나열할 때처럼 feature를 미리 열거하지 않아도 되어야
                한다.
            </p>}/>

            <h2>{t("Neurons, Layers and Activation Functions", "Neuron, layer, activation function")}</h2>
            <T en={<p>
                A neuron, also called a unit, computes a weighted sum of its inputs, adds a constant, and applies a scalar function. A fully
                connected layer consists of neurons that all read the same input vector. In matrix form, layer <M x="l"/> computes
            </p>} ko={<p>
                Neuron(unit이라고도 한다)은 입력의 가중합에 상수를 더한 뒤 스칼라 함수를 적용한다. Fully connected layer는 같은 입력 벡터를 읽는
                neuron들로 이루어진다. <M x="l"/>번째 layer의 계산을 행렬로 쓰면 다음과 같다.
            </p>}/>
            <Equation x="z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \varphi\big(z^{(l)}\big), \qquad a^{(0)} = x" terms={[
                ["x", t("input of the network", "신경망의 입력")],
                ["a^{(l)}", t("activations of layer l, a vector with one component per neuron", "l번째 layer의 activation. neuron마다 한 성분을 갖는 벡터")],
                ["z^{(l)}", t("weighted sums of layer l before the scalar function is applied", "스칼라 함수를 적용하기 전 l번째 layer의 가중합")],
                ["W^{(l)}", t("weights. Row i contains the weights of neuron i", "weight. i번째 행이 i번째 neuron의 weight이다")],
                ["b^{(l)}", t("biases, one per neuron", "bias. neuron마다 하나")],
                ["\\varphi", t("new term: activation function, applied to each component", "새로 추가된 항. activation function. 성분마다 적용한다")],
            ]}/>
            <T en={<>
                <p>
                    Layers between the input and the output are called hidden layers. The number of units in a hidden layer is its width, and the number of layers is the depth of the network. The last layer has no activation function. Its output{" "}
                    <M x="z^{(L)}"/> is interpreted as on the previous page: as a mean in regression and as scores in classification. The hidden layers are therefore the feature map{" "}
                    <M x="\phi(x) = a^{(L-1)}"/> of a linear model.
                </p>
                <p>
                    Row <M x="i"/> of the equation is one neuron. Its weighted sum is an affine function of its input, so the
                    condition <M x="z_i = 0"/> defines a hyperplane, the weights are its normal vector, and the bias determines its offset from the
                    origin. With <M x="n_l"/> units in layer <M x="l"/>, the layer has <M x="n_l (n_{l-1} + 1)"/> parameters and needs{" "}
                    <M x="n_l n_{l-1}"/> multiplications per input.
                </p>
                <p>
                    The activation function must be nonlinear. If <M x="\varphi"/> is the identity, two layers give{" "}
                    <M x="W^{(2)}(W^{(1)}x + b^{(1)}) + b^{(2)} = (W^{(2)}W^{(1)})\,x + (W^{(2)}b^{(1)} + b^{(2)})"/>, which is a single
                    affine layer. Additional layers would then add parameters but no new functions. Table 1 compares the rectified linear unit (ReLU) with two functions that saturate.
                </p>
            </>} ko={<>
                <p>
                    입력과 출력 사이에 있는 layer를 hidden layer라고 한다. Hidden layer의 unit 수를 width, layer의 수를 depth라고 한다. 마지막 layer에는 activation function을 적용하지 않는다. 출력 <M x="z^{(L)}"/>은 앞 페이지와 같이 regression에서는 평균,
                    classification에서는 score로 해석한다. 따라서 hidden layer 전체는 linear model의 feature map <M x="\phi(x) = a^{(L-1)}"/>에 해당한다.
                </p>
                <p>
                    식의 <M x="i"/>번째 행이 neuron 하나이다. 가중합은 그 입력에 대한 affine 함수이므로 조건 <M x="z_i = 0"/>은 hyperplane을
                    정의한다. Weight는 이 hyperplane의 법선 벡터이고 bias는 원점에서 떨어진 정도를 정한다. <M x="l"/>번째 layer의 unit이 <M x="n_l"/>개이면 파라미터는{" "}
                    <M x="n_l (n_{l-1} + 1)"/>개이고, 입력 하나를 계산할 때 곱셈을 <M x="n_l n_{l-1}"/>번 한다.
                </p>
                <p>
                    Activation function은 비선형이어야 한다. <M x="\varphi"/>가 항등 함수이면 두 layer의 합성은{" "}
                    <M x="W^{(2)}(W^{(1)}x + b^{(1)}) + b^{(2)} = (W^{(2)}W^{(1)})\,x + (W^{(2)}b^{(1)} + b^{(2)})"/>이 되어 affine layer
                    하나와 같다. 이 경우 layer를 추가하면 파라미터만 늘고 표현할 수 있는 함수는 늘지 않는다. 표 1은 ReLU(rectified linear unit)를 saturation이 있는 두 함수와 비교한 것이다.
                </p>
            </>}/>
            <table>
                <caption>{t("Table 1. Activation functions and their derivatives", "표 1. Activation function과 그 미분")}</caption>
                <thead><tr><th>{t("name", "이름")}</th><th><M x="\varphi(z)"/></th><th>{t("range", "치역")}</th><th><M x="\varphi'(z)"/></th><th><M x="\max \varphi'"/></th></tr></thead>
                <tbody>
                    <tr><th>ReLU</th><td><M x="\max(0, z)"/></td><td><M x="[0, \infty)"/></td><td><M x="\mathbb{1}[z > 0]"/></td><td>1</td></tr>
                    <tr><th>logistic sigmoid</th><td><M x="\sigma(z) = 1/(1 + e^{-z})"/></td><td><M x="(0, 1)"/></td><td><M x="\sigma(z)(1 - \sigma(z))"/></td><td>1/4</td></tr>
                    <tr><th>tanh</th><td><M x="\tanh z"/></td><td><M x="(-1, 1)"/></td><td><M x="1 - \tanh^2 z"/></td><td>1</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The derivative of the sigmoid and of tanh tends to 0 as <M x="|z|"/> grows. This behavior is called saturation, and it reduces the
                gradients computed in training. ReLU does not saturate for <M x="z > 0"/>, but its derivative is 0 for <M x="z < 0"/>. A unit
                whose weighted sum is negative for every training example therefore receives no gradient and is not changed as long as this holds. At{" "}
                <M x="z = 0"/> ReLU is not differentiable, and implementations use the value 0.
            </p>} ko={<p>
                Sigmoid와 tanh의 미분은 <M x="|z|"/>가 커지면 0에 가까워진다. 이 현상을 saturation이라고 하며, 학습에서 계산하는 gradient를 작게 만든다.
                ReLU는 <M x="z > 0"/>에서 saturation이 없지만 <M x="z < 0"/>에서 미분이 0이다. 따라서 모든 학습 example에서 가중합이 음수인 unit은
                gradient를 받지 못하며, 이 상태가 유지되는 동안 바뀌지 않는다. <M x="z = 0"/>에서는 미분이 존재하지 않으므로 구현에서는 0을 사용한다.
            </p>}/>
            <Example title={t("XOR with two hidden units", "hidden unit 두 개로 계산하는 XOR")}>
                <T en={<p>
                    No affine function separates the two classes of XOR. The following network computes the label exactly (Goodfellow et al., 2016, section 6.1). Both hidden units have the weights <M x="(1, 1)"/>:
                </p>} ko={<p>
                    XOR의 두 class를 분리하는 affine 함수는 없다. 다음 신경망은 label을 정확히 계산한다(Goodfellow et al., 2016, 6.1절). 두 hidden unit의 weight는 모두 <M x="(1, 1)"/>이다.
                </p>}/>
                <Equation x="a_1 = \max(0,\, x_1 + x_2), \qquad a_2 = \max(0,\, x_1 + x_2 - 1), \qquad f = a_1 - 2 a_2" terms={[
                    ["x_1, x_2", t("inputs, 0 or 1", "입력. 0 또는 1")],
                    ["a_1, a_2", t("activations of the hidden units", "hidden unit의 activation")],
                    ["f", t("output of the network", "신경망의 출력")],
                ]}/>
                <table>
                    <thead><tr><th><M x="(x_1, x_2)"/></th><th><M x="(a_1, a_2)"/></th><th><M x="f"/></th></tr></thead>
                    <tbody>
                        <tr><td>(0, 0)</td><td>(0, 0)</td><td>0</td></tr>
                        <tr><td>(0, 1)</td><td>(1, 0)</td><td>1</td></tr>
                        <tr><td>(1, 0)</td><td>(1, 0)</td><td>1</td></tr>
                        <tr><td>(1, 1)</td><td>(2, 1)</td><td>0</td></tr>
                    </tbody>
                </table>
                <T en={<p>
                    The hidden layer maps both points of class 1 to <M x="(1, 0)"/>. In the coordinates <M x="(a_1, a_2)"/> the classes are separated by the line <M x="a_1 - 2a_2 = 1/2"/>. The nonlinear map has made the problem linearly separable.
                </p>} ko={<p>
                    Hidden layer는 class 1의 두 점을 모두 <M x="(1, 0)"/>으로 보낸다. 좌표 <M x="(a_1, a_2)"/>에서 두 class는 직선 <M x="a_1 - 2a_2 = 1/2"/>로 분리된다. 비선형 변환을 거친 뒤 문제가 linearly separable해진 것이다.
                </p>}/>
            </Example>

            <h2>{t("One Hidden Layer in One Dimension", "입력이 하나인 hidden layer 하나")}</h2>
            <T en={<p>
                For a single input <M x="x \in \mathbb{R}"/> and one hidden layer of <M x="n"/> ReLU units, the network is
            </p>} ko={<p>
                입력이 실수 <M x="x"/> 하나이고 ReLU unit이 <M x="n"/>개인 hidden layer가 하나 있으면 신경망은 다음과 같다.
            </p>}/>
            <Equation x="f(x) = c + \sum_{i=1}^{n} v_i \max(0,\, w_i x + b_i)" terms={[
                ["c", t("bias of the output", "출력의 bias")],
                ["v_i", t("weight of the output for hidden unit i", "hidden unit i에 대한 출력의 weight")],
                ["w_i, b_i", t("weight and bias of hidden unit i", "hidden unit i의 weight와 bias")],
                ["n", t("width of the hidden layer", "hidden layer의 width")],
            ]}/>
            <Theorem title={t("number of linear pieces", "선형 조각의 수")}>
                <T en={<p>
                    The function <M x="f"/> is continuous and piecewise affine with at most <M x="n + 1"/> pieces. Conversely, every continuous piecewise affine function on <M x="[0, 1]"/> with <M x="n"/> pieces is computed on this interval by such a network with <M x="n"/> units.
                </p>} ko={<p>
                    함수 <M x="f"/>는 연속이고 piecewise affine이며 조각은 최대 <M x="n + 1"/>개이다. 역으로, 구간 <M x="[0, 1]"/>에서 연속이고 조각이 <M x="n"/>개인 모든 piecewise affine 함수는 unit이 <M x="n"/>개인 이러한 신경망으로 이 구간에서 표현된다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>A unit with <M x="w_i \ne 0"/> is affine on both sides of the point <M x="t_i = -b_i / w_i"/>, and a unit with <M x="w_i = 0"/> is constant. The sum can change its slope only at the points{" "}
                        <M x="t_i"/>. At most <M x="n"/> points divide the real line into at most <M x="n + 1"/> intervals.</li>
                    <li>Let the function <M x="g"/> have the breakpoints <M x="0 = t_1 < t_2 < \dots < t_n < 1"/>, where <M x="t_1"/> is the left end, and the slopes <M x="s_1, \dots, s_n"/> on the intervals to the right of
                        them. Choose <M x="c = g(0)"/>, <M x="v_1 = s_1"/>, <M x="v_i = s_i - s_{i-1}"/> and the units <M x="\max(0, x - t_i)"/>.</li>
                    <li>On the interval after <M x="t_k"/> exactly the units <M x="1, \dots, k"/> are active, so the slope of <M x="f"/> is <M x="v_1 + \dots + v_k = s_k"/>. Since <M x="f(0) = g(0)"/> and all slopes agree, <M x="f = g"/> on <M x="[0, 1]"/>.</li>
                </ol>} ko={<ol>
                    <li><M x="w_i \ne 0"/>인 unit은 점 <M x="t_i = -b_i / w_i"/>의 양쪽에서 각각 affine이고, <M x="w_i = 0"/>인 unit은 상수이다. 따라서 합의 기울기는 점 <M x="t_i"/>에서만 바뀔 수 있다. 최대 <M x="n"/>개의 점은 실수 전체를 최대{" "}
                        <M x="n + 1"/>개의 구간으로 나눈다.</li>
                    <li>함수 <M x="g"/>의 기울기가 바뀌는 점을 <M x="0 = t_1 < t_2 < \dots < t_n < 1"/>이라 하고(<M x="t_1"/>은 왼쪽 끝), 각 점의 오른쪽 구간에서의 기울기를 <M x="s_1, \dots, s_n"/>이라 하자.{" "}
                        <M x="c = g(0)"/>, <M x="v_1 = s_1"/>, <M x="v_i = s_i - s_{i-1}"/>로 정하고 unit은 <M x="\max(0, x - t_i)"/>로 둔다.</li>
                    <li><M x="t_k"/> 다음 구간에서는 unit <M x="1, \dots, k"/>만 0이 아니므로 <M x="f"/>의 기울기는 <M x="v_1 + \dots + v_k = s_k"/>이다. <M x="f(0) = g(0)"/>이고 모든 기울기가 같으므로 <M x="[0, 1]"/>에서 <M x="f = g"/>이다.</li>
                </ol>}/>
            </Proof>

            <h2>{t("Universal Approximation", "Universal approximation")}</h2>
            <T en={<p>
                Piecewise affine functions approximate every continuous function, and the theorem above turns this fact into a statement about networks. The construction is explicit and gives the number of units for a required accuracy.
            </p>} ko={<p>
                Piecewise affine 함수로 모든 연속함수를 근사할 수 있으므로, 앞의 정리에 의해 신경망에 대해서도 같은 결론을 얻는다. 아래의 구성은 구체적이며, 요구하는 정확도에 필요한 unit의 수를 알려 준다.
            </p>}/>
            <Theorem title={t("approximation by one hidden layer in one dimension", "입력이 하나일 때 hidden layer 하나에 의한 근사")}>
                <T en={<p>
                    Let <M x="g : [0, 1] \to \mathbb{R}"/> be continuous. For every <M x="\varepsilon > 0"/> there is a network <M x="f"/> with one hidden layer of ReLU units and <M x="|f(x) - g(x)| \le \varepsilon"/> on <M x="[0, 1]"/>. With <M x="n"/> units the error can be made at most
                </p>} ko={<p>
                    <M x="g : [0, 1] \to \mathbb{R}"/>가 연속이라 하자. 모든 <M x="\varepsilon > 0"/>에 대해, ReLU unit으로 이루어진 hidden layer 하나를 갖고 <M x="[0, 1]"/>에서 <M x="|f(x) - g(x)| \le \varepsilon"/>인 신경망 <M x="f"/>가 존재한다. Unit이{" "}
                    <M x="n"/>개일 때 오차는 다음 값 이하로 만들 수 있다.
                </p>}/>
                <Equation x="\max_{x \in [0,1]} |f(x) - g(x)| \le \frac{M}{2n} \;\text{ if } |g(x) - g(x')| \le M |x - x'|, \qquad \le \frac{C}{8 n^2} \;\text{ if } |g''| \le C" terms={[
                    ["f, g", t("network and target function", "신경망과 근사할 함수")],
                    ["n", t("number of hidden units", "hidden unit의 수")],
                    ["M", t("Lipschitz constant of g", "g의 Lipschitz 상수")],
                    ["C", t("bound on the second derivative of g, if it exists", "g의 이계 미분이 존재할 때 그 크기의 상한")],
                    ["x, x'", t("points in [0, 1]", "[0, 1]의 점")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>Let <M x="h = 1/n"/> and let <M x="f"/> be the piecewise affine function that equals <M x="g"/> at the points <M x="0, h, 2h, \dots, 1"/>. It has <M x="n"/> pieces, so a network with <M x="n"/> units computes it.</li>
                    <li>In an interval <M x="[a, a + h]"/> write <M x="x = a + sh"/> with <M x="0 \le s \le 1"/>. Then <M x="f(x) = (1 - s)\, g(a) + s\, g(a + h)"/>, and therefore{" "}
                        <M x="|f(x) - g(x)| \le (1 - s)|g(a) - g(x)| + s |g(a + h) - g(x)|"/>.</li>
                    <li>A continuous function on a closed interval is uniformly continuous. For large <M x="n"/> both differences are at most <M x="\varepsilon"/>, which proves the first claim. With the Lipschitz condition the right side is at most{" "}
                        <M x="(1 - s) M s h + s M (1 - s) h = 2 s (1 - s) M h \le M h / 2"/>.</li>
                    <li>For the second bound fix <M x="x"/> strictly inside the interval and choose <M x="\kappa"/> such that <M x="e(t) = g(t) - f(t) - \kappa (t - a)(t - a - h)"/> vanishes at <M x="t = x"/>. It also vanishes at both ends. By Rolle's theorem, applied twice,{" "}
                        <M x="e''(\xi) = g''(\xi) - 2\kappa = 0"/> at some <M x="\xi"/>. Hence{" "}
                        <M x="|g(x) - f(x)| = \tfrac{1}{2} |g''(\xi)| \cdot s(1 - s) h^2 \le C h^2 / 8"/>.</li>
                </ol>} ko={<ol>
                    <li><M x="h = 1/n"/>이라 하고, 점 <M x="0, h, 2h, \dots, 1"/>에서 <M x="g"/>와 같은 piecewise affine 함수를 <M x="f"/>라 하자. 조각이 <M x="n"/>개이므로 unit이 <M x="n"/>개인 신경망으로 표현된다.</li>
                    <li>구간 <M x="[a, a + h]"/>에서 <M x="x = a + sh"/>, <M x="0 \le s \le 1"/>로 쓰면 <M x="f(x) = (1 - s)\, g(a) + s\, g(a + h)"/>이다. 따라서{" "}
                        <M x="|f(x) - g(x)| \le (1 - s)|g(a) - g(x)| + s |g(a + h) - g(x)|"/>이다.</li>
                    <li>닫힌 구간에서 연속인 함수는 uniformly continuous하므로 <M x="n"/>이 충분히 크면 두 차이가 모두 <M x="\varepsilon"/> 이하이다. 이로써 첫째 주장이 증명된다. Lipschitz 조건이 있으면 우변은{" "}
                        <M x="(1 - s) M s h + s M (1 - s) h = 2 s (1 - s) M h \le M h / 2"/>이다.</li>
                    <li>둘째 상한을 위해 구간 내부의 <M x="x"/>를 고정하고, <M x="e(t) = g(t) - f(t) - \kappa (t - a)(t - a - h)"/>가 <M x="t = x"/>에서 0이 되도록 <M x="\kappa"/>를 정한다. 이 함수는 구간의 양 끝에서도 0이다. Rolle의 정리를 두
                        번 적용하면 어떤 <M x="\xi"/>에서 <M x="e''(\xi) = g''(\xi) - 2\kappa = 0"/>이다. 따라서 <M x="|g(x) - f(x)| = \tfrac{1}{2} |g''(\xi)| \cdot s(1 - s) h^2 \le C h^2 / 8"/>이다.</li>
                </ol>}/>
            </Proof>
            <table>
                <caption>{t("Table 2. Largest error of the constructed network for g(x) = sin 2πx, evaluated at 20,001 points, and the bound C/(8n²) with C = 4π²", "표 2. g(x) = sin 2πx에 대해 위와 같이 구성한 신경망의 최대 오차(점 20,001개에서 계산)와 상한 C/(8n²). C = 4π²")}</caption>
                <thead><tr><th><M x="n"/></th>{[2, 4, 8, 16, 32].map((n) => <th key={n}>{n}</th>)}</tr></thead>
                <tbody>
                    <tr><th>{t("error", "오차")}</th><td>1.000</td><td>0.211</td><td>0.0704</td><td>0.0188</td><td>0.00479</td></tr>
                    <tr><th>{t("bound", "상한")}</th><td>1.234</td><td>0.308</td><td>0.0771</td><td>0.0193</td><td>0.00482</td></tr>
                </tbody>
            </table>
            <T en={<>
                <p>
                    Doubling the width divides the error by about 4, as the bound predicts. For inputs of any dimension, Cybenko (1989) proved that networks with one hidden layer of sigmoidal units approximate every continuous function on the unit cube, and
                    Hornik et al. (1989) proved it for every nondecreasing activation function with the limits 0 and 1. Leshno et al. (1993) showed that a locally bounded, piecewise continuous activation function has this property exactly when it is not a polynomial. ReLU is covered by the last result.
                </p>
                <p>
                    These theorems state that suitable parameters exist. They do not bound the width in high dimension, where a grid with spacing <M x="h"/> has <M x="h^{-d}"/> cells, and they do not state that gradient descent finds the parameters or that a
                    network that fits <M x="N"/> examples is close to <M x="g"/> elsewhere.
                </p>
            </>} ko={<>
                <p>
                    상한에서 예상되는 대로, width를 두 배로 늘리면 오차가 약 1/4이 된다. 입력의 차원이 임의일 때, Cybenko(1989)는 sigmoid 형태의 unit으로 이루어진 hidden layer 하나로 단위 정육면체 위의 모든 연속함수를 근사할 수 있음을 증명했다. Hornik et
                    al.(1989)은 감소하지 않고 극한이 0과 1인 모든 activation function에 대해 이를 증명했다. Leshno et al.(1993)은 locally bounded이고 piecewise continuous인 activation function이 이 성질을 가질 필요충분조건이 다항식이 아닌 것임을 보였다. ReLU는 마지막
                    결과에 포함된다.
                </p>
                <p>
                    이 정리들은 적절한 파라미터가 존재한다는 것을 말한다. 차원이 높을 때 필요한 width를 제한하지는 않으며, 간격이 <M x="h"/>인 격자의 칸은 <M x="h^{-d}"/>개로 늘어난다. Gradient descent가 그 파라미터를 찾는다는 것도,{" "}
                    <M x="N"/>개의 example에 맞춘 신경망이 다른 곳에서도 <M x="g"/>에 가깝다는 것도 보장하지 않는다.
                </p>
            </>}/>

            <h2>{t("Depth Separation", "Depth에 의한 차이")}</h2>
            <T en={<p>
                One hidden layer suffices for approximation, so the use of several layers needs a different justification. Composition multiplies the number of pieces, whereas addition of units only adds to it. Telgarsky (2016) uses this difference to separate
                deep from shallow networks. The following special case has a short proof. Let <M x="T"/> be the tent map, which rises from 0 to 1 on <M x="[0, \tfrac12]"/> and falls back to 0 on{" "}
                <M x="[\tfrac12, 1]"/>, and let <M x="s_L"/> be its <M x="L"/>-fold composition:
            </p>} ko={<p>
                근사에는 hidden layer 하나로 충분하므로, layer를 여러 개 쓰는 이유는 따로 설명해야 한다. Unit을 더하면 조각의 수는 더해지지만, 함수를 합성하면 조각의 수가 곱해진다. Telgarsky(2016)는 이 차이를 이용하여 깊은 신경망과 얕은 신경망을 구별했다. 다음은 증명이
                짧은 특수한 경우이다. <M x="T"/>를 <M x="[0, \tfrac12]"/>에서 0에서 1로 증가하고 <M x="[\tfrac12, 1]"/>에서 다시 0으로 감소하는 tent map이라 하고, <M x="s_L"/>을 <M x="T"/>를 <M x="L"/>번 합성한 함수라 하자.
            </p>}/>
            <Equation x="T(x) = 2\max(0, x) - 4\max\big(0, x - \tfrac{1}{2}\big), \qquad s_L = \underbrace{T \circ T \circ \dots \circ T}_{L \text{ times}}" terms={[
                ["T", t("tent map on [0, 1], computed by two ReLU units", "[0, 1] 위의 tent map. ReLU unit 두 개로 계산한다")],
                ["s_L", t("L-fold composition, a sawtooth function", "L번 합성한 함수. sawtooth function")],
                ["L", t("number of compositions", "합성 횟수")],
            ]}/>
            <Theorem title={t("a deep network for the sawtooth function", "sawtooth function과 깊은 신경망")}>
                <T en={<p>
                    On <M x="[0, 1]"/> the function <M x="s_L"/> is computed by a network with <M x="L"/> hidden layers of 2 ReLU units each. Every network with one hidden layer of fewer than <M x="2^{L-1}"/> ReLU units has an error of at least{" "}
                    <M x="1/2"/> at some point of <M x="[0, 1]"/>.
                </p>} ko={<p>
                    <M x="[0, 1]"/>에서 <M x="s_L"/>은 ReLU unit이 2개씩인 hidden layer <M x="L"/>개를 갖는 신경망으로 계산된다. ReLU unit이 <M x="2^{L-1}"/>개보다 적은 hidden layer 하나만 갖는 신경망은 모두 <M x="[0, 1]"/>의 어떤 점에서 오차가{" "}
                    <M x="1/2"/> 이상이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>The equation for <M x="T"/> is a hidden layer with 2 units followed by an affine map. The affine map and the weighted sums of the next copy of <M x="T"/> combine into one affine map, so <M x="L"/> copies need{" "}
                        <M x="L"/> hidden layers.</li>
                    <li><M x="s_L"/> is affine between neighboring points <M x="k / 2^L"/> and has the value 0 there for even <M x="k"/> and 1 for odd <M x="k"/>. For <M x="L = 0"/> this is the function <M x="s_0(x) = x"/> at 0 and 1. For the induction use{" "}
                        <M x="s_L = s_{L-1} \circ T"/>: <M x="T"/> is affine between the points <M x="k/2^L"/> and maps them to <M x="k / 2^{L-1}"/> or to <M x="(2^L - k) / 2^{L-1}"/>, whose numerators have the same parity as <M x="k"/>.</li>
                    <li>Divide <M x="[0, 1]"/> into the <M x="2^{L-1}"/> intervals <M x="[2j / 2^L, (2j + 2) / 2^L]"/>. On each, <M x="s_L"/> has the values 0, 1, 0 at the left end, the middle and the right end.</li>
                    <li>A network with <M x="n < 2^{L-1}"/> units changes its slope at no more than <M x="n"/> points, so at least one of these intervals has no such point in its interior. There the network is affine, and its value in the middle is the mean of its values at the ends.</li>
                    <li>If all errors on this interval were less than <M x="1/2"/>, the values at the ends would be less than <M x="1/2"/> and the value in the middle greater than <M x="1/2"/>, which contradicts step 4.</li>
                </ol>} ko={<ol>
                    <li><M x="T"/>의 식은 unit 2개인 hidden layer와 affine 변환으로 이루어진다. 이 affine 변환과 다음 <M x="T"/>의 가중합은 affine 변환 하나로 합쳐지므로, <M x="T"/>를 <M x="L"/>번 합성하면 hidden layer <M x="L"/>개가 된다.</li>
                    <li><M x="s_L"/>은 이웃한 점 <M x="k / 2^L"/> 사이에서 affine이고, 그 점에서의 값은 <M x="k"/>가 짝수이면 0, 홀수이면 1이다. <M x="L = 0"/>일 때는 0과 1에서 <M x="s_0(x) = x"/>이므로 성립한다. 귀납 단계에서는{" "}
                        <M x="s_L = s_{L-1} \circ T"/>를 쓴다. <M x="T"/>는 점 <M x="k/2^L"/> 사이에서 affine이고 이 점들을 <M x="k / 2^{L-1}"/> 또는 <M x="(2^L - k) / 2^{L-1}"/>로 보내며, 두 분자는 <M x="k"/>와 홀짝이 같다.</li>
                    <li><M x="[0, 1]"/>을 <M x="2^{L-1}"/>개의 구간 <M x="[2j / 2^L, (2j + 2) / 2^L]"/>로 나눈다. 각 구간의 왼쪽 끝, 가운데, 오른쪽 끝에서 <M x="s_L"/>의 값은 0, 1, 0이다.</li>
                    <li>Unit이 <M x="n < 2^{L-1}"/>개인 신경망의 기울기는 최대 <M x="n"/>개의 점에서 바뀌므로, 내부에 그러한 점이 없는 구간이 적어도 하나 있다. 이 구간에서 신경망은 affine이고, 가운데의 값은 양 끝의 값의 평균이다.</li>
                    <li>이 구간의 모든 점에서 오차가 <M x="1/2"/>보다 작다면 양 끝의 값은 <M x="1/2"/>보다 작고 가운데의 값은 <M x="1/2"/>보다 커야 한다. 이는 4와 모순이다.</li>
                </ol>}/>
            </Proof>
            <T en={<>
                <p>
                    For <M x="L = 10"/> the deep network has 20 hidden units and <M x="6L + 1 = 61"/> parameters. A network with one hidden layer needs at least 512 units, and thus 1,537 parameters, for an error below 1/2. The number of pieces is also bounded
                    from above. If the outputs of a layer have <M x="p"/> common pieces, a unit of the next layer changes sign at most once in each of them. A layer with <M x="n"/> units therefore multiplies the number of pieces by at most <M x="n + 1"/>, and{" "}
                    <M x="L"/> layers give at most <M x="(n + 1)^L"/>.
                </p>
                <p>
                    The theorem compares the best parameters for one particular function. It does not imply that a deep network is better for every function or that training finds the construction.
                </p>
            </>} ko={<>
                <p>
                    <M x="L = 10"/>이면 깊은 신경망의 hidden unit은 20개, 파라미터는 <M x="6L + 1 = 61"/>개이다. Hidden layer가 하나인 신경망의 오차가 1/2보다 작으려면 unit이 512개 이상, 즉 파라미터가 1,537개 이상 필요하다. 조각의 수에는 상한도 있다. 한 layer의 출력들이
                    공통으로 <M x="p"/>개의 조각을 가지면, 다음 layer의 unit은 각 조각에서 부호가 최대 한 번 바뀐다. 따라서 unit이 <M x="n"/>개인 layer는 조각의 수를 최대 <M x="n + 1"/>배로 늘리고, layer가 <M x="L"/>개이면 조각은 최대{" "}
                    <M x="(n + 1)^L"/>개이다.
                </p>
                <p>
                    이 정리는 특정한 함수 하나에 대해 가장 좋은 파라미터를 비교한 것이다. 모든 함수에서 깊은 신경망이 유리하다거나, 학습으로 이러한 구성을 찾을 수 있다는 뜻은 아니다.
                </p>
            </>}/>

            <h2>{t("Linear Regions in the Plane", "평면에서의 linear region")}</h2>
            <T en={<p>
                For several inputs the points at which a unit changes its slope form a hyperplane. In the plane, the <M x="n"/> units of the first hidden layer define <M x="n"/> lines. Between the lines the set of active units is constant, and the network is affine. This
                set is called the activation pattern, and a maximal connected set on which the network is affine is called a linear region.
            </p>} ko={<p>
                입력이 여러 개이면 unit의 기울기가 바뀌는 점은 hyperplane을 이룬다. 평면에서 첫 hidden layer의 unit <M x="n"/>개는 직선 <M x="n"/>개를 정의한다. 직선 사이의 영역에서는 0이 아닌 값을 출력하는 unit의 집합이 일정하고 신경망은 affine이다. 이 집합을
                activation pattern이라 하고, 신경망이 affine인 최대의 연결 집합을 linear region이라 한다.
            </p>}/>
            <Theorem title={t("regions of one hidden layer in the plane", "평면에서 hidden layer 하나가 만드는 영역")}>
                <T en={<p>
                    <M x="n"/> lines divide the plane into at most <M x="1 + n + \tfrac{n(n-1)}{2}"/> regions. The bound is attained if every two lines intersect and no three have a common point.
                </p>} ko={<p>
                    직선 <M x="n"/>개는 평면을 최대 <M x="1 + n + \tfrac{n(n-1)}{2}"/>개의 영역으로 나눈다. 모든 두 직선이 만나고 한 점에서 만나는 세 직선이 없으면 이 값에 도달한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Without lines there is one region. The line number <M x="k + 1"/> meets the <M x="k"/> earlier lines in at most <M x="k"/> points, which divide it into at most <M x="k + 1"/> segments. Each segment divides one existing region into two, so at most{" "}
                    <M x="k + 1"/> regions are added. The sum <M x="1 + \sum_{k=0}^{n-1} (k + 1) = 1 + \tfrac{n(n+1)}{2}"/> equals the stated number. Under the additional condition all intersection points exist and are distinct, and equality holds in every step.
                </p>} ko={<p>
                    직선이 없으면 영역은 하나이다. <M x="k + 1"/>번째 직선은 앞의 직선 <M x="k"/>개와 최대 <M x="k"/>개의 점에서 만나고, 이 점들에 의해 최대 <M x="k + 1"/>개의 부분으로 나뉜다. 각 부분은 기존의 영역 하나를 둘로 나누므로 영역은 최대{" "}
                    <M x="k + 1"/>개 늘어난다. 합 <M x="1 + \sum_{k=0}^{n-1} (k + 1) = 1 + \tfrac{n(n+1)}{2}"/>은 주장한 값과 같다. 추가 조건이 있으면 모든 교점이 존재하고 서로 다르므로 각 단계에서 등호가 성립한다.
                </p>}/>
            </Proof>
            <T en={<p>
                In <M x="d"/> dimensions the corresponding maximum is <M x="\sum_{j=0}^{d} \binom{n}{j}"/>, a polynomial in <M x="n"/>. Montúfar et al. (2014) show that the largest number of regions of a deep ReLU network grows exponentially with the depth. The units of the second hidden layer are not affine
                in the input, so the sets on which their weighted sum is 0 are bent at the lines of the first layer. This is visible in Figure 1 with two hidden layers.
            </p>} ko={<p>
                <M x="d"/>차원에서 최댓값은 <M x="\sum_{j=0}^{d} \binom{n}{j}"/>이며 <M x="n"/>의 다항식이다. Montúfar et al.(2014)은 깊은 ReLU 신경망에서 영역의 최대 개수가 depth에 대해 지수적으로 증가함을 보였다. 둘째 hidden layer의 unit은 입력에 대해 affine이
                아니므로, 가중합이 0인 집합은 첫 layer의 직선에서 꺾인다. 그림 1에서 hidden layer를 2개로 하면 이를 확인할 수 있다.
            </p>}/>

            <h2>{t("Symmetries and Nonconvexity", "대칭성과 nonconvexity")}</h2>
            <T en={<>
                <p>Different parameters can define the same function. Two families of changes leave a ReLU network unchanged:</p>
                <ul>
                    <li><strong>Permutation.</strong> Two units of a hidden layer can be exchanged together with their input and output weights.</li>
                    <li><strong>Scaling.</strong> Since <M x="\max(0, cz) = c \max(0, z)"/> for <M x="c > 0"/>, the input weights and the bias of a unit can be multiplied by <M x="c"/> if its output weights are divided by <M x="c"/>.</li>
                </ul>
                <p>The permutation symmetry is sufficient to show that the convexity of the linear model is lost.</p>
            </>} ko={<>
                <p>서로 다른 파라미터가 같은 함수를 나타낼 수 있다. ReLU 신경망에서는 다음 두 가지 변경이 함수를 바꾸지 않는다.</p>
                <ul>
                    <li><strong>순서의 교환.</strong> 한 hidden layer의 두 unit을 입력 weight, 출력 weight와 함께 맞바꾼다.</li>
                    <li><strong>크기의 변경.</strong> <M x="c > 0"/>이면 <M x="\max(0, cz) = c \max(0, z)"/>이므로, unit의 입력 weight와 bias에 <M x="c"/>를 곱하고 출력 weight를 <M x="c"/>로 나눌 수 있다.</li>
                </ul>
                <p>순서의 교환만으로도 linear model의 convexity가 유지되지 않음을 보일 수 있다.</p>
            </>}/>
            <Theorem title={t("the objective of an MLP is not convex", "MLP의 목적함수는 convex가 아니다")}>
                <T en={<p>
                    Consider the mean cross-entropy <M x="J"/> on the four points of XOR for the network with two hidden ReLU units and the score <M x="z"/> as output. <M x="J"/> is not a convex function of the parameters. If both hidden units have the same input weights and bias, then <M x="J \ge \tfrac{1}{2} \log 2"/>.
                </p>} ko={<p>
                    Hidden ReLU unit이 두 개이고 score <M x="z"/>를 출력하는 신경망에서, XOR의 네 점에 대한 평균 cross-entropy <M x="J"/>를 생각하자. <M x="J"/>는 파라미터에 대해 convex가 아니다. 두 hidden unit의 입력 weight와 bias가 같으면{" "}
                    <M x="J \ge \tfrac{1}{2} \log 2"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<ol>
                    <li>With equal input weights <M x="w"/> the score is <M x="z = c + v \max(0, w^{\top}x + b)"/>, a monotone function of <M x="u = w^{\top}x"/>. Assume that it is nondecreasing. Otherwise replace <M x="u"/> by <M x="-u"/> below.</li>
                    <li>The two points of class 0 and the two points of class 1 have the same midpoint, so their values of <M x="u"/> have the same mean. The two values of one class therefore lie between those of the other. If the values of class 0 are the outer ones, comparing the points with
                        the largest <M x="u"/> of each class gives <M x="z_0 \ge z_1"/>. If the values of class 1 are the outer ones, comparing the points with the smallest <M x="u"/> gives <M x="z_0 \ge z_1"/>.</li>
                    <li>These two points contribute <M x="\log(1 + e^{z_0}) + \log(1 + e^{-z_1}) \ge \log(1 + e^{z_1}) + \log(1 + e^{-z_1}) \ge 2 \log 2"/>, where the last step uses <M x="(1 + e^{z})(1 + e^{-z}) = 2 + e^{z} + e^{-z} \ge 4"/>. Division by 4 gives{" "}
                        <M x="J \ge \tfrac12 \log 2 = 0.3466"/>.</li>
                    <li>The network of the example, with the output <M x="z = 2(a_1 - 2a_2) - 1"/>, has the scores <M x="\mp 1"/> and <M x="J = \log(1 + e^{-1}) = 0.3133"/>. Exchanging its hidden units gives the same value. In the middle of the two parameter
                        vectors both units have the same input weights and bias, so <M x="J \ge 0.3466"/> there. The value of a convex function at the midpoint is at most the mean of the values at the ends, so <M x="J"/> is not convex.</li>
                </ol>} ko={<ol>
                    <li>입력 weight <M x="w"/>가 같으면 score는 <M x="z = c + v \max(0, w^{\top}x + b)"/>이고 <M x="u = w^{\top}x"/>의 monotone 함수이다. 감소하지 않는 함수라고 하자. 그렇지 않으면 아래에서 <M x="u"/> 대신 <M x="-u"/>를 쓴다.</li>
                    <li>Class 0의 두 점과 class 1의 두 점은 중점이 같으므로 <M x="u"/>의 평균도 같다. 따라서 한 class의 두 값은 다른 class의 두 값 사이에 있다. Class 0의 값이 바깥쪽이면 각 class에서 <M x="u"/>가 가장 큰 점끼리 비교하여{" "}
                        <M x="z_0 \ge z_1"/>이다. Class 1의 값이 바깥쪽이면 각 class에서 <M x="u"/>가 가장 작은 점끼리 비교하여 <M x="z_0 \ge z_1"/>이다.</li>
                    <li>이 두 점의 loss의 합은 <M x="\log(1 + e^{z_0}) + \log(1 + e^{-z_1}) \ge \log(1 + e^{z_1}) + \log(1 + e^{-z_1}) \ge 2 \log 2"/>이다. 마지막 부등식은 <M x="(1 + e^{z})(1 + e^{-z}) = 2 + e^{z} + e^{-z} \ge 4"/>에서 나온다.
                        4로 나누면 <M x="J \ge \tfrac12 \log 2 = 0.3466"/>이다.</li>
                    <li>출력을 <M x="z = 2(a_1 - 2a_2) - 1"/>로 바꾼 예제의 신경망은 score가 <M x="\mp 1"/>이고 <M x="J = \log(1 + e^{-1}) = 0.3133"/>이다. 두 hidden unit을 맞바꾸어도 값이 같다. 두 파라미터 벡터의 중점에서는 두 unit의 입력 weight와 bias가 같으므로{" "}
                        <M x="J \ge 0.3466"/>이다. Convex 함수의 중점에서의 값은 양 끝의 값의 평균 이하이므로 <M x="J"/>는 convex가 아니다.</li>
                </ol>}/>
            </Proof>
            <T en={<p>
                Gradient descent on a network can therefore end at different values of the objective, depending on the initial weights. Equal initial weights must be avoided in any case. If two units have the same input weights and the same output weights, they receive the same gradient and
                remain equal in every step, so the network behaves as if it had one unit. Random initial weights exclude this case. Their appropriate scale is derived on the page <PageLink slug="normalization"/>.
            </p>} ko={<p>
                따라서 신경망에 gradient descent를 적용하면 weight의 초깃값에 따라 목적함수의 서로 다른 값에서 끝날 수 있다. Weight의 초깃값을 모두 같게 두는 것은 피해야 한다. 두 unit의 입력 weight와 출력 weight가 같으면 두 unit은 같은 gradient를 받아 모든 step에서 같은 값을
                유지하고, 신경망은 unit이 하나인 것과 같아진다. 무작위 초깃값을 쓰면 이 경우를 피할 수 있다. 초깃값의 적절한 크기는 <PageLink slug="normalization"/> 페이지에서 유도한다.
            </p>}/>

            <Algorithm code={`def mlp(x):
    a ← x
    for l in 1, ..., L − 1:
        a ← φ(W[l] a + b[l])                            # 1
    return W[L] a + b[L]                                # 2

def train(X, y):
    W[l] ← random with variance 2 / n[l − 1], b[l] ← 0  # 3
    repeat:
        z ← mlp(X), keeping every activation            # 4
        J ← mean loss of z against y                    # 5
        g ← derivatives of J by all W[l] and b[l]       # 6
        W, b ← W − η g_W, b − η g_b                     # 7`} steps={[
                {
                    en: "In the implementation the examples are the rows of a matrix, and the layer computes a Wᵀ + b for all of them at once. The cost per example is the sum of the products of neighboring widths.",
                    ko: "구현에서는 example을 행렬의 행으로 놓고 모든 example에 대해 a Wᵀ + b를 한 번에 계산한다. Example 하나의 계산량은 이웃한 두 layer의 width를 곱해 더한 값이다.",
                },
                {
                    en: "The last layer has no activation function. The softmax or the sigmoid is part of the loss.",
                    ko: "마지막 layer에는 activation function이 없다. Softmax 또는 sigmoid는 loss에 포함하여 계산한다.",
                },
                {
                    en: "Different random weights make the units different. Biases can start at 0, because the weights already differ.",
                    ko: "Weight를 무작위로 정하여 unit이 서로 달라지게 한다. Weight가 이미 다르므로 bias의 초깃값은 0이어도 된다.",
                },
                {
                    en: "The activations are needed again in line 6.",
                    ko: "Activation은 6에서 다시 사용한다.",
                },
                {
                    en: "The squared error or the cross-entropy, as derived for linear models.",
                    ko: "Linear model에서 유도한 squared error 또는 cross-entropy이다.",
                },
                {
                    en: <>The derivatives by all parameters are computed together at about three times the cost of line 4. The method is derived on the page <PageLink slug="backpropagation"/>.</>,
                    ko: <>모든 파라미터에 대한 미분을 4의 약 세 배의 계산량으로 한꺼번에 구한다. 방법은 <PageLink slug="backpropagation"/> 페이지에서 유도한다.</>,
                },
                {
                    en: <>Gradient descent. The page <PageLink slug="optimization"/> treats the choice of the learning rate and faster methods.</>,
                    ko: <>Gradient descent이다. Learning rate의 선택과 더 빠른 방법은 <PageLink slug="optimization"/> 페이지에서 다룬다.</>,
                },
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 trains a network on 120 points in the plane by gradient descent with <M x="\eta = 1"/> on the whole data set. The networks and the data are generated from seeds, so every run can be repeated and is identical in the Python implementation. With one hidden layer of ReLU
                units, each unit contributes one straight fold to the output surface, and the number of activation patterns is at most the number of regions derived above. With tanh the surface is smooth, and the thin curves mark the inflection of each unit.
            </p>} ko={<p>
                그림 1에서는 평면 위의 점 120개에 대해, 데이터 전체를 사용하고 <M x="\eta = 1"/>인 gradient descent로 신경망을 학습한다. 신경망의 초깃값과 데이터는 seed로 생성하므로 같은 학습을 반복할 수 있고, Python 구현의 결과와도 같다. ReLU unit으로 이루어진 hidden layer가
                하나이면 unit마다 출력 곡면에 직선으로 꺾인 자리가 하나씩 생기고, activation pattern의 수는 앞에서 구한 영역의 최대 개수를 넘지 않는다. tanh를 쓰면 곡면이 매끄럽고, 가는 선은 각 unit의 변곡점을 나타낸다.
            </p>}/>
            <MlpLab/>
            <table>
                <caption>{t("Table 3. Number of runs, out of 100 initial weights (seeds 0 to 99), that classify all 120 points of the XOR set after 1,000 steps. One hidden layer of ReLU units, η = 1", "표 3. 초깃값 100개(seed 0~99) 중 1,000 step 이후 XOR dataset의 점 120개를 모두 올바르게 분류한 학습의 수. ReLU unit으로 이루어진 hidden layer 하나, η = 1")}</caption>
                <thead><tr><th>{t("width", "width")}</th>{[2, 3, 4, 8].map((n) => <th key={n}>{n}</th>)}</tr></thead>
                <tbody><tr><th>{t("successful runs", "성공한 학습")}</th><td>15</td><td>53</td><td>81</td><td>100</td></tr></tbody>
            </table>
            <T en={<>
                <p>
                    Two units can represent the solution, but gradient descent finds it in only 15 of 100 runs. The other 85 runs with two units end near three values of the objective:
                </p>
                <ul>
                    <li>In 54 runs <M x="J \approx 0.35"/>. Two of the four clusters are classified with certainty, and the other two, which have different labels, are both given the probability 1/2. The value is <M x="\tfrac12 \cdot 0 + \tfrac12 \log 2 = 0.3466"/>.</li>
                    <li>In 19 runs <M x="J \approx 0.48"/>. One cluster is classified with certainty, and the other three share one probability. The best shared value is the relative frequency 1/3 or 2/3 of their labels, which gives{" "}
                        <M x="\tfrac34 \big(\log 3 - \tfrac23 \log 2\big) = 0.4774"/>.</li>
                    <li>In 12 runs <M x="J \approx 0.04"/>. All clusters are separated, but 2 of the 120 points lie on the wrong side.</li>
                </ul>
                <p>
                    With additional units it becomes more probable that some of them start in a position from which the solution is reached. The width required for training is thus larger than the width required for representation.
                </p>
            </>} ko={<>
                <p>
                    Unit 두 개로 해를 표현할 수 있지만, gradient descent가 이를 찾은 것은 100번 중 15번이다. Unit이 두 개인 나머지 85번의 학습은 목적함수의 세 가지 값 부근에서 끝난다.
                </p>
                <ul>
                    <li>54번은 <M x="J \approx 0.35"/>이다. 네 cluster 중 둘은 확률 0 또는 1로 올바르게 분류하고, label이 서로 다른 나머지 둘에는 모두 확률 1/2을 부여한다. 이때의 값은{" "}
                        <M x="\tfrac12 \cdot 0 + \tfrac12 \log 2 = 0.3466"/>이다.</li>
                    <li>19번은 <M x="J \approx 0.48"/>이다. 한 cluster만 확률 0 또는 1로 올바르게 분류하고, 나머지 셋에는 같은 확률을 부여한다. 이때 가장 좋은 확률은 세 cluster에서 label 1의 비율인 1/3 또는 2/3이며, 값은{" "}
                        <M x="\tfrac34 \big(\log 3 - \tfrac23 \log 2\big) = 0.4774"/>이다.</li>
                    <li>12번은 <M x="J \approx 0.04"/>이다. 모든 cluster가 분리되지만 점 120개 중 2개가 경계의 반대쪽에 있다.</li>
                </ul>
                <p>
                    Unit을 늘리면 그중 일부가 해에 도달할 수 있는 초깃값을 가질 확률이 커진다. 따라서 학습에 필요한 width는 함수를 표현하는 데 필요한 width보다 크다.
                </p>
            </>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>No guarantee for training.</strong> The approximation theorems concern the existence of parameters. The objective is not convex, and Table 3 shows runs that end at a much larger value than the best one.</li>
                <li><strong>Behavior outside the data.</strong> A ReLU network is affine far from the origin along every ray, because the signs of all weighted sums stop changing at some distance. The score then in general grows linearly, and the predicted probability approaches 0 or 1 without any support by data.</li>
                <li><strong>High dimension.</strong> The construction of the approximation theorem needs a number of units that grows exponentially with the dimension of the input. Practical networks depend on structure in the data.</li>
                <li><strong>No use of structure.</strong> A fully connected layer has one weight for each pair of input and unit. For an image it would have to learn the same pattern separately at every position. The page <PageLink slug="cnn"/> shares weights between positions.</li>
            </ul>} ko={<ul>
                <li><strong>학습에 대한 보장이 없다.</strong> 근사 정리는 파라미터의 존재에 관한 것이다. 목적함수는 convex가 아니며, 표 3에는 가장 좋은 값보다 훨씬 큰 값에서 끝난 학습이 있다.</li>
                <li><strong>데이터 밖에서의 출력.</strong> 원점에서 나가는 반직선을 따라 각 unit의 부호는 충분히 먼 곳에서 더 바뀌지 않으므로, ReLU 신경망은 먼 곳에서 affine이다. 이때 score의 크기는 일반적으로 선형으로 커지고, 데이터의 근거가 없어도 예측 확률이 0 또는 1에 가까워진다.</li>
                <li><strong>높은 차원.</strong> 근사 정리의 구성을 그대로 쓰면 필요한 unit의 수가 입력의 차원에 대해 지수적으로 늘어난다. 실제 신경망의 성능은 데이터에 구조가 있다는 사실에 의존한다.</li>
                <li><strong>입력의 구조를 이용하지 않는다.</strong> Fully connected layer는 입력과 unit의 쌍마다 weight를 하나씩 갖는다. 이미지에서는 같은 패턴을 위치마다 따로 학습해야 한다. <PageLink slug="cnn"/> 페이지에서는 여러 위치가 weight를 공유한다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/foundations/mlp.py", code: python}, {path: "document/src/engine/mlp.ts", code: typescript},
                {path: "python/ai/foundations/approximation.py", code: approximation},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>G. Cybenko, <a href="https://doi.org/10.1007/BF02551274">Approximation by superpositions of a sigmoidal function</a>, Mathematics of Control, Signals and Systems, 1989.</li>
                <li>K. Hornik, M. Stinchcombe, H. White, <a href="https://doi.org/10.1016/0893-6080(89)90020-8">Multilayer feedforward networks are universal approximators</a>, Neural Networks, 1989.</li>
                <li>M. Leshno, V. Ya. Lin, A. Pinkus, S. Schocken, <a href="https://doi.org/10.1016/S0893-6080(05)80131-5">Multilayer feedforward networks with a nonpolynomial activation function can approximate any function</a>, Neural Networks, 1993.</li>
                <li>G. Montúfar, R. Pascanu, K. Cho, Y. Bengio, <a href="https://arxiv.org/abs/1402.1869">On the Number of Linear Regions of Deep Neural Networks</a>, NeurIPS 2014.</li>
                <li>M. Telgarsky, <a href="https://arxiv.org/abs/1602.04485">Benefits of depth in neural networks</a>, COLT 2016.</li>
                <li>I. Goodfellow, Y. Bengio, A. Courville, <a href="https://www.deeplearningbook.org/">Deep Learning</a>, chapter 6, MIT Press, 2016.</li>
            </ul>
        </>
    )
}

export default Mlp
