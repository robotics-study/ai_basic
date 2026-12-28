import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import NormalizationLab from "../views/NormalizationLab"
import python from "../../../python/ai/foundations/mlp.py?raw"
import typescript from "../engine/mlp.ts?raw"

const Normalization = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                In a deep network, the activations and the gradients are multiplied by a factor at every layer. If the factor differs from 1, their size changes exponentially with the
                depth, and the first layers receive gradients that are too small or too large for training. This page derives this factor and three remedies: the variance of the initial weights, normalization of
                the activations, and residual connections. For each remedy it also shows what the method does not repair.
            </p>} ko={<p>
                깊은 신경망에서는 layer를 지날 때마다 activation과 gradient에 어떤 비율이 곱해진다. 이 비율이 1이 아니면 크기가 depth에 따라 지수적으로 변하고, 앞쪽 layer의 gradient가 학습하기에
                너무 작거나 너무 커진다. 이 페이지에서는 이 비율과 세 가지 대책을 유도한다. Weight 초깃값의 분산, activation의 normalization, residual connection이다. 각 대책으로 해결되지 않는
                부분도 함께 다룬다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                The network is the multilayer perceptron of the page <PageLink slug="mlp"/> with <M x="L"/> layers. Backpropagation passes the derivative of the loss through the same weights in reverse order:
            </p>} ko={<p>
                <PageLink slug="mlp"/> 페이지의 multilayer perceptron에 layer가 <M x="L"/>개 있다고 하자. Backpropagation은 loss의 미분을 같은 weight를 통해 반대 순서로 전달한다.
            </p>}/>
            <Equation x="\begin{aligned} z^{(l)} &= W^{(l)} a^{(l-1)} + b^{(l)}, & a^{(l)} &= \phi(z^{(l)}) \\ \delta^{(l)} &= \phi'(z^{(l)}) \odot \big(W^{(l+1)\top} \delta^{(l+1)}\big), & \frac{\partial L}{\partial W^{(l)}} &= \delta^{(l)} a^{(l-1)\top} \end{aligned}" terms={[
                ["z^{(l)}, a^{(l)}", t("weighted sums and activations of layer l. The input is a⁽⁰⁾", "layer l의 가중합과 activation. 입력은 a⁽⁰⁾")],
                ["W^{(l)}, b^{(l)}", t("weights and bias of layer l", "layer l의 weight와 bias")],
                ["\\phi", t("activation function, applied to every element", "원소마다 적용하는 activation function")],
                ["\\delta^{(l)}", t("derivative of the loss L with respect to z⁽ˡ⁾", "loss L을 z⁽ˡ⁾로 미분한 값")],
                ["\\odot", t("element-wise product", "원소별 곱")],
            ]}/>
            <T en={<p>
                Both recursions contain one weight matrix and one activation function per layer. The gradient of the weights is a product of a forward and a backward quantity. The aim is that the sizes of <M x="z^{(l)}"/> and{" "}
                <M x="\delta^{(l)}"/> depend little on <M x="l"/>, at the start and during training. The size is measured by the root mean square (rms) of the elements.
            </p>} ko={<p>
                두 점화식에는 layer마다 weight 행렬과 activation function이 하나씩 들어 있으며, weight의 gradient는 순방향 값과 역방향 값의 곱이다. 목표는 학습을 시작할 때와 학습하는 동안{" "}
                <M x="z^{(l)}"/>과 <M x="\delta^{(l)}"/>의 크기가 <M x="l"/>에 거의 의존하지 않게 하는 것이다. 크기는 원소의 root mean square(rms)로 나타낸다.
            </p>}/>

            <h2>Initialization</h2>
            <T en={<p>
                The initial weights are independent samples with mean 0, and the bias is 0. Mean 0 alone does not determine a useful scale. The required variance follows from the propagation of the second moment.
            </p>} ko={<p>
                Weight의 초깃값은 평균이 0인 분포에서 독립적으로 추출하고 bias는 0으로 둔다. 평균이 0이라는 조건만으로는 적절한 크기가 정해지지 않는다. 필요한 분산은 이차 모멘트가 layer를 지나면서 어떻게
                변하는지를 계산하여 구한다.
            </p>}/>
            <Theorem title={t("variance propagation", "분산의 전파")}>
                <T en={<p>
                    Let <M x="z = \sum_{i=1}^{n} w_i a_i"/> with independent weights of mean 0 that are also independent of <M x="a"/>, and let <M x="a_i = \max(z'_i, 0)"/>, where every <M x="z'_i"/> has the same
                    distribution, symmetric around 0. Then <M x="\operatorname{Var}(z) = \tfrac{n}{2} \operatorname{Var}(w) \operatorname{Var}(z')"/>.
                </p>} ko={<p>
                    <M x="z = \sum_{i=1}^{n} w_i a_i"/>에서 weight는 평균이 0이고 서로 독립이며 <M x="a"/>와도 독립이라 하자. 또 <M x="a_i = \max(z'_i, 0)"/>이고 모든 <M x="z'_i"/>의 분포가
                    같으며 0에 대해 대칭이라 하자. 그러면 <M x="\operatorname{Var}(z) = \tfrac{n}{2} \operatorname{Var}(w) \operatorname{Var}(z')"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The mean of <M x="z"/> is 0, and for <M x="i \ne j"/> the expectation <M x="\mathbb{E}[w_i w_j a_i a_j]"/> is 0. Hence{" "}
                    <M x="\operatorname{Var}(z) = \sum_i \mathbb{E}[w_i^2]\,\mathbb{E}[a_i^2] = n \operatorname{Var}(w)\,\mathbb{E}[a^2]"/>. By symmetry, the positive and the negative values of <M x="z'"/> contribute equally to its
                    second moment, and the ReLU removes the negative ones. So <M x="\mathbb{E}[a^2] = \tfrac12 \mathbb{E}[z'^2] = \tfrac12 \operatorname{Var}(z')"/>.
                </p>} ko={<p>
                    <M x="z"/>의 평균은 0이고, <M x="i \ne j"/>이면 <M x="\mathbb{E}[w_i w_j a_i a_j] = 0"/>이다. 따라서{" "}
                    <M x="\operatorname{Var}(z) = \sum_i \mathbb{E}[w_i^2]\,\mathbb{E}[a_i^2] = n \operatorname{Var}(w)\,\mathbb{E}[a^2]"/>이다. 대칭성에 의해 <M x="z'"/>의 양수 값과 음수 값은 이차 모멘트에 같은 크기로
                    기여하고, ReLU는 음수 값을 없앤다. 따라서 <M x="\mathbb{E}[a^2] = \tfrac12 \mathbb{E}[z'^2] = \tfrac12 \operatorname{Var}(z')"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The variance is preserved if <M x="\operatorname{Var}(w) = 2/n"/>, the initialization of He et al. (2015a). The backward recursion has the same form with <M x="W^{\top}"/>. A unit then receives the
                derivatives of the <M x="n'"/> units that read it, and the condition is <M x="\operatorname{Var}(w) = 2/n'"/>, provided the backward signal is treated as independent of the weights. For layers of equal width the
                two conditions agree. The hyperbolic tangent is approximately the identity near 0, so the factor <M x="\tfrac12"/> is absent and the conditions are <M x="1/n"/> and <M x="1/n'"/>. Glorot and
                Bengio (2010) use the compromise <M x="2/(n + n')"/>.
            </p>} ko={<p>
                <M x="\operatorname{Var}(w) = 2/n"/>이면 분산이 유지된다. 이것이 He et al.(2015a)의 initialization이다. 역방향의 점화식은 <M x="W^{\top}"/>를 사용하는 같은 형태이다. Unit 하나는 자신의 출력을 읽는{" "}
                <M x="n'"/>개 unit의 미분을 받으므로, 역방향 신호를 weight와 독립으로 취급하면 조건은 <M x="\operatorname{Var}(w) = 2/n'"/>이다. 모든 layer의 width가 같으면 두 조건은 일치한다. Hyperbolic tangent는 0
                근처에서 항등 함수에 가까우므로 <M x="\tfrac12"/>이 없고, 조건은 각각 <M x="1/n"/>과 <M x="1/n'"/>이다. Glorot와 Bengio(2010)는 두 조건을 절충한 <M x="2/(n + n')"/>를 사용한다.
            </p>}/>
            <Example title={t("a variance of 1/n with ReLU", "ReLU에서 분산을 1/n로 정한 경우")}>
                <T en={<p>
                    With <M x="\operatorname{Var}(w) = 1/n"/> the variance is halved at every layer. After 20 layers it is <M x="2^{-20} \approx 10^{-6}"/> of its initial value and the rms is{" "}
                    <M x="2^{-10} \approx 10^{-3}"/> of it. With <M x="3/n"/> the factor is <M x="1.5"/>, and after 20 layers the variance is <M x="1.5^{20} \approx 3300"/> times as large.
                </p>} ko={<p>
                    <M x="\operatorname{Var}(w) = 1/n"/>이면 분산이 layer마다 절반이 된다. 20개 layer를 지나면 분산은 처음의 <M x="2^{-20} \approx 10^{-6}"/>배, rms는{" "}
                    <M x="2^{-10} \approx 10^{-3}"/>배이다. <M x="3/n"/>이면 비율이 <M x="1.5"/>이므로 20개 layer 뒤의 분산은 <M x="1.5^{20} \approx 3300"/>배가 된다.
                </p>}/>
            </Example>

            <h3>{t("Finite Width", "유한한 width")}</h3>
            <T en={<p>
                The theorem describes an average over initializations. One network can deviate from it, and the deviation grows with the depth.
            </p>} ko={<p>
                위 정리는 초깃값에 대한 평균을 나타낸다. 신경망 하나의 값은 이 평균과 다를 수 있으며, 그 차이는 depth에 따라 커진다.
            </p>}/>
            <Theorem title={t("fluctuation between initializations", "초깃값에 따른 변동")}>
                <T en={<p>
                    Let all layers have <M x="n"/> ReLU units, zero bias and Gaussian weights of variance <M x="2/n"/>, and let <M x="q_l = \tfrac{2}{n} \lVert a^{(l-1)} \rVert^2"/> for a fixed input. The ratios{" "}
                    <M x="q_{l+1}/q_l"/> are independent for different <M x="l"/> and have mean 1 and variance <M x="5/n"/>. Therefore <M x="\mathbb{E}[q_{l+k}/q_l] = 1"/> and{" "}
                    <M x="\mathbb{E}[(q_{l+k}/q_l)^2] = (1 + 5/n)^k"/>.
                </p>} ko={<p>
                    모든 layer가 ReLU unit <M x="n"/>개로 이루어지고, bias는 0, weight는 분산이 <M x="2/n"/>인 Gaussian 분포를 따른다고 하자. 고정한 입력에 대해{" "}
                    <M x="q_l = \tfrac{2}{n} \lVert a^{(l-1)} \rVert^2"/>이라 하면, 비율 <M x="q_{l+1}/q_l"/>은 서로 다른 <M x="l"/>에서 독립이고 평균은 1, 분산은 <M x="5/n"/>이다. 따라서{" "}
                    <M x="\mathbb{E}[q_{l+k}/q_l] = 1"/>이고 <M x="\mathbb{E}[(q_{l+k}/q_l)^2] = (1 + 5/n)^k"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Given <M x="a^{(l-1)}"/>, the components of <M x="z^{(l)}"/> are independent Gaussian variables with variance <M x="q_l"/>, so <M x="z^{(l)} = \sqrt{q_l}\, g"/> with standard Gaussian{" "}
                    <M x="g"/>. This gives <M x="q_{l+1}/q_l = \tfrac{2}{n} \sum_i \max(g_i, 0)^2"/>, whose distribution does not depend on <M x="a^{(l-1)}"/>. Since{" "}
                    <M x="\mathbb{E}[\max(g, 0)^2] = \tfrac12"/> and <M x="\mathbb{E}[\max(g, 0)^4] = \tfrac32"/>, the mean is 1 and the variance is{" "}
                    <M x="\tfrac{4}{n} (\tfrac32 - \tfrac14) = \tfrac5n"/>. The second statement is the product over <M x="k"/> independent ratios.
                </p>} ko={<p>
                    <M x="a^{(l-1)}"/>이 주어지면 <M x="z^{(l)}"/>의 성분은 분산이 <M x="q_l"/>인 독립 Gaussian 변수이다. 따라서 표준 Gaussian 변수 <M x="g"/>로{" "}
                    <M x="z^{(l)} = \sqrt{q_l}\, g"/>라 쓸 수 있고, <M x="q_{l+1}/q_l = \tfrac{2}{n} \sum_i \max(g_i, 0)^2"/>이다. 이 분포는 <M x="a^{(l-1)}"/>에 의존하지 않는다.{" "}
                    <M x="\mathbb{E}[\max(g, 0)^2] = \tfrac12"/>, <M x="\mathbb{E}[\max(g, 0)^4] = \tfrac32"/>이므로 평균은 1이고 분산은{" "}
                    <M x="\tfrac{4}{n} (\tfrac32 - \tfrac14) = \tfrac5n"/>이다. 둘째 결과는 독립인 비율 <M x="k"/>개의 곱에서 나온다.
                </p>}/>
            </Proof>
            <T en={<p>
                The mean stays 1 while the second moment grows, so a few initializations have large values and typical ones have small values. The spread is governed by <M x="L/n"/>. For 38 ratios with{" "}
                <M x="n = 32"/> the second moment is <M x="(1 + 5/32)^{38} \approx 250"/>. Hanin (2018) derives the corresponding result for the gradients, with the sum of the reciprocal widths in the exponent.
            </p>} ko={<p>
                평균은 1로 유지되지만 이차 모멘트는 커진다. 따라서 일부 초깃값에서는 값이 크고 대부분의 초깃값에서는 작다. 변동의 크기는 <M x="L/n"/>이 정한다. <M x="n = 32"/>이고 비율이 38개이면 이차 모멘트는{" "}
                <M x="(1 + 5/32)^{38} \approx 250"/>이다. Hanin(2018)은 gradient에 대해서도 이에 해당하는 결과를 유도했으며, 이때 지수는 width의 역수의 합으로 정해진다.
            </p>}/>

            <h3>{t("Correlation Between Inputs", "입력 사이의 상관")}</h3>
            <T en={<p>
                Preserving the size does not preserve the differences between examples. Two inputs with correlation <M x="\rho_l"/> between their weighted sums at layer <M x="l"/> have the following correlation at the next layer, in the
                limit of large width with zero bias.
            </p>} ko={<p>
                크기가 유지되어도 example 사이의 차이까지 유지되는 것은 아니다. Layer <M x="l"/>에서 두 입력의 가중합 사이의 상관계수가 <M x="\rho_l"/>이라 하자. Bias가 0이고 width가 충분히 크면 다음 layer의
                상관계수는 아래와 같다.
            </p>}/>
            <Equation x="\rho_{l+1} = \frac{1}{\pi} \Big( \sqrt{1 - \rho_l^2} + \rho_l\, (\pi - \arccos \rho_l) \Big)" terms={[
                ["\\rho_l", t("new term: correlation of the weighted sums of two inputs at layer l", "새로 추가된 항. layer l에서 두 입력의 가중합 사이의 상관계수")],
            ]}/>
            <Proof>
                <T en={<p>
                    Let <M x="u, v"/> be standard Gaussian variables with correlation <M x="\rho"/> and <M x="k(\rho) = \mathbb{E}[\max(u, 0) \max(v, 0)]"/>. The covariance of the next layer is <M x="2k(\rho)"/>, and its variance
                    is <M x="2k(1) = 1"/>. For Gaussian variables the derivative by the correlation is the expectation of the product of the derivatives, so{" "}
                    <M x="k'(\rho) = P(u > 0, v > 0)"/>. Writing <M x="u"/> and <M x="v"/> as projections of one isotropic vector on two directions with angle <M x="\arccos\rho"/>, this probability is{" "}
                    <M x="(\pi - \arccos\rho)/(2\pi)"/>. Integration from <M x="\rho = -1"/>, where <M x="k = 0"/>, gives{" "}
                    <M x="k(\rho) = \tfrac{1}{2\pi}\big(\sqrt{1 - \rho^2} + \rho\,(\pi - \arccos\rho)\big)"/>.
                </p>} ko={<p>
                    <M x="u, v"/>를 상관계수가 <M x="\rho"/>인 표준 Gaussian 변수라 하고 <M x="k(\rho) = \mathbb{E}[\max(u, 0) \max(v, 0)]"/>이라 하자. 다음 layer의 공분산은 <M x="2k(\rho)"/>, 분산은{" "}
                    <M x="2k(1) = 1"/>이다. Gaussian 변수에서 이 기댓값을 상관계수로 미분하면 두 함수의 도함수를 곱한 것의 기댓값이 되므로 <M x="k'(\rho) = P(u > 0, v > 0)"/>이다. <M x="u"/>와{" "}
                    <M x="v"/>를 등방성 벡터 하나를 사잇각이 <M x="\arccos\rho"/>인 두 방향에 투영한 값으로 보면 이 확률은 <M x="(\pi - \arccos\rho)/(2\pi)"/>이다. <M x="k = 0"/>인{" "}
                    <M x="\rho = -1"/>부터 적분하면 <M x="k(\rho) = \tfrac{1}{2\pi}\big(\sqrt{1 - \rho^2} + \rho\,(\pi - \arccos\rho)\big)"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The map increases every <M x="\rho < 1"/> and has the fixed point 1. Two orthogonal inputs have correlation 0.32 after one layer, 0.49 after two, 0.86 after ten and 0.97 after thirty. A deep ReLU network with a correct weight
                variance therefore starts with nearly the same direction of activations for all inputs.
            </p>} ko={<p>
                이 식은 <M x="\rho < 1"/>인 모든 값을 증가시키며 고정점은 1이다. 직교하는 두 입력의 상관계수는 한 layer 뒤에 0.32, 두 layer 뒤에 0.49, 열 layer 뒤에 0.86, 서른 layer 뒤에 0.97이다. 따라서 weight의 분산을
                올바르게 정한 깊은 ReLU 신경망에서도, 학습을 시작할 때 모든 입력의 activation이 거의 같은 방향을 갖는다.
            </p>}/>

            <h2>Batch Normalization</h2>
            <T en={<p>
                The initial variance controls the size only at the start of training. Batch normalization (Ioffe &amp; Szegedy, 2015) imposes it at every step by standardizing each unit over the batch:
            </p>} ko={<p>
                초깃값의 분산은 학습을 시작할 때의 크기만 정한다. Batch normalization(Ioffe &amp; Szegedy, 2015)은 각 unit을 batch에 대해 표준화하여 매 step에서 크기를 정한다.
            </p>}/>
            <Equation x="\hat z_n = \frac{z_n - \mu_{\mathcal{B}}}{\sigma_{\mathcal{B}}}, \qquad \operatorname{BN}(z_n) = \gamma\, \hat z_n + \beta, \qquad \mu_{\mathcal{B}} = \frac{1}{B} \sum_{n} z_n, \quad \sigma_{\mathcal{B}}^2 = \frac{1}{B} \sum_n (z_n - \mu_{\mathcal{B}})^2 + \epsilon" terms={[
                ["z_n", t("weighted sum of one unit for example n of the batch", "batch의 n번째 example에 대한 한 unit의 가중합")],
                ["\\mu_{\\mathcal{B}}, \\sigma_{\\mathcal{B}}^2", t("new terms: mean and variance over the batch. In a convolutional layer they are taken over the batch and all positions of a feature map", "새로 추가된 항. batch에 대한 평균과 분산. convolutional layer에서는 batch와 feature map의 모든 위치에 대해 구한다")],
                ["\\hat z_n", t("new term: standardized value", "새로 추가된 항. 표준화한 값")],
                ["\\gamma, \\beta", t("new terms: learned scale and shift, one pair per unit or feature map, initially 1 and 0", "새로 추가된 항. 학습되는 scale과 shift. unit 또는 feature map마다 한 쌍이며 초깃값은 1과 0")],
                ["B", t("batch size", "batch size")],
                ["\\epsilon", t("small positive constant, 10⁻⁵ here", "작은 양의 상수. 여기에서는 10⁻⁵")],
            ]}/>
            <T en={<p>
                The mean and the variance depend on the weighted sums, so they must be differentiated as well. Treating them as constants would give a gradient that changes the bias without any effect on the output.
            </p>} ko={<p>
                평균과 분산도 가중합의 함수이므로 함께 미분해야 한다. 이들을 상수로 취급하면, gradient가 bias를 변화시키더라도 출력에는 아무 영향이 없다.
            </p>}/>
            <Theorem title={t("Jacobian of the standardization", "표준화의 Jacobian")}>
                <Equation x="\frac{\partial \hat z_n}{\partial z_m} = \frac{1}{\sigma_{\mathcal{B}}} \Big( \delta_{nm} - \frac{1}{B} - \frac{\hat z_n \hat z_m}{B} \Big)" terms={[
                    ["\\delta_{nm}", t("1 if n = m, otherwise 0", "n = m이면 1, 아니면 0")],
                    ["\\hat z_n, z_m", t("standardized value of example n and weighted sum of example m", "example n의 표준화한 값과 example m의 가중합")],
                    ["\\sigma_{\\mathcal{B}}", t("standard deviation of the batch, including ε", "ε을 포함한 batch의 표준편차")],
                    ["B", t("batch size", "batch size")],
                ]}/>
                <T en={<p>
                    For <M x="\epsilon = 0"/> the matrix maps the vector of ones and the vector <M x="\hat z"/> to 0.
                </p>} ko={<p>
                    <M x="\epsilon = 0"/>이면 모든 성분이 1인 벡터와 벡터 <M x="\hat z"/>는 이 행렬에 의해 0이 된다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    <M x="\partial \mu/\partial z_m = 1/B"/>. From <M x="\sigma^2 = \tfrac1B \sum_n (z_n - \mu)^2 + \epsilon"/> and <M x="\sum_n (z_n - \mu) = 0"/> follows{" "}
                    <M x="2\sigma\, \partial\sigma/\partial z_m = \tfrac2B (z_m - \mu)"/>, so <M x="\partial \sigma/\partial z_m = \hat z_m/B"/>. The quotient rule gives{" "}
                    <M x="\frac{\delta_{nm} - 1/B}{\sigma} - \frac{z_n - \mu}{\sigma^2} \cdot \frac{\hat z_m}{B}"/>, which is the stated expression. The matrix is symmetric. Its row sums are{" "}
                    <M x="\tfrac1\sigma(1 - 1 - \tfrac1B \hat z_n \sum_m \hat z_m) = 0"/>. For <M x="\epsilon = 0"/>, <M x="\sum_m \hat z_m^2 = B"/>, and the product with <M x="\hat z"/> is{" "}
                    <M x="\tfrac1\sigma(\hat z_n - 0 - \hat z_n) = 0"/>.
                </p>} ko={<p>
                    <M x="\partial \mu/\partial z_m = 1/B"/>이다. <M x="\sigma^2 = \tfrac1B \sum_n (z_n - \mu)^2 + \epsilon"/>과 <M x="\sum_n (z_n - \mu) = 0"/>에서{" "}
                    <M x="2\sigma\, \partial\sigma/\partial z_m = \tfrac2B (z_m - \mu)"/>, 즉 <M x="\partial \sigma/\partial z_m = \hat z_m/B"/>이다. 몫의 미분법을 적용하면{" "}
                    <M x="\frac{\delta_{nm} - 1/B}{\sigma} - \frac{z_n - \mu}{\sigma^2} \cdot \frac{\hat z_m}{B}"/>이고 이는 정리의 식과 같다. 이 행렬은 대칭이고 행의 합은{" "}
                    <M x="\tfrac1\sigma(1 - 1 - \tfrac1B \hat z_n \sum_m \hat z_m) = 0"/>이다. <M x="\epsilon = 0"/>이면 <M x="\sum_m \hat z_m^2 = B"/>이므로 <M x="\hat z"/>와의 곱은{" "}
                    <M x="\tfrac1\sigma(\hat z_n - 0 - \hat z_n) = 0"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                Backpropagation multiplies by this matrix. It removes from the gradient of a unit the component that would shift all examples equally and the component that would scale them, because neither changes the output. The remaining gradient is divided by{" "}
                <M x="\sigma_{\mathcal{B}}"/>. The gradient of one example contains contributions of all others.
            </p>} ko={<p>
                Backpropagation은 이 행렬을 곱한다. 모든 example을 똑같이 이동시키는 성분과 똑같은 비율로 확대하는 성분은 출력을 바꾸지 않으므로, 한 unit의 gradient에서 이 두 성분이 제거된다. 나머지는{" "}
                <M x="\sigma_{\mathcal{B}}"/>로 나누어진다. Example 하나의 gradient에는 다른 모든 example의 기여가 포함된다.
            </p>}/>
            <Example title={t("a batch of four", "크기가 4인 batch")}>
                <T en={<p>
                    For <M x="z = (1, 1, 3, 3)"/> and <M x="\epsilon = 0"/>, <M x="\mu = 2"/>, <M x="\sigma = 1"/> and <M x="\hat z = (-1, -1, 1, 1)"/>. The entry <M x="(1, 1)"/> is{" "}
                    <M x="1 - \tfrac14 - \tfrac14 = \tfrac12"/>, the entry <M x="(1, 2)"/> is <M x="0 - \tfrac14 - \tfrac14 = -\tfrac12"/> and the entry <M x="(1, 3)"/> is{" "}
                    <M x="0 - \tfrac14 + \tfrac14 = 0"/>. A derivative <M x="(1, 0, 0, 0)"/> by <M x="\hat z"/> thus becomes <M x="(\tfrac12, -\tfrac12, 0, 0)"/> by <M x="z"/>. With only two examples,{" "}
                    <M x="\hat z = (-1, 1)"/> for every pair of different values, and the Jacobian is 0.
                </p>} ko={<p>
                    <M x="z = (1, 1, 3, 3)"/>, <M x="\epsilon = 0"/>이면 <M x="\mu = 2"/>, <M x="\sigma = 1"/>, <M x="\hat z = (-1, -1, 1, 1)"/>이다. <M x="(1, 1)"/> 성분은{" "}
                    <M x="1 - \tfrac14 - \tfrac14 = \tfrac12"/>, <M x="(1, 2)"/> 성분은 <M x="0 - \tfrac14 - \tfrac14 = -\tfrac12"/>, <M x="(1, 3)"/> 성분은{" "}
                    <M x="0 - \tfrac14 + \tfrac14 = 0"/>이다. 따라서 <M x="\hat z"/>에 대한 미분이 <M x="(1, 0, 0, 0)"/>이면 <M x="z"/>에 대한 미분은 <M x="(\tfrac12, -\tfrac12, 0, 0)"/>이다. Example이 두
                    개뿐이면 서로 다른 어떤 두 값에 대해서도 <M x="\hat z"/>가 <M x="(-1, 1)"/> 또는 <M x="(1, -1)"/>이며 Jacobian은 0이다.
                </p>}/>
            </Example>
            <Theorem title={t("invariance to the scale of the weights", "weight의 크기에 대한 불변성")}>
                <T en={<p>
                    Let <M x="w"/> be the weights of a normalized unit and <M x="\epsilon = 0"/>. For <M x="\alpha > 0"/>, <M x="L(\alpha w) = L(w)"/>,{" "}
                    <M x="\nabla L(\alpha w) = \tfrac1\alpha \nabla L(w)"/> and <M x="w^{\top} \nabla L(w) = 0"/>.
                </p>} ko={<p>
                    <M x="w"/>를 normalization이 적용된 unit의 weight라 하고 <M x="\epsilon = 0"/>이라 하자. <M x="\alpha > 0"/>이면 <M x="L(\alpha w) = L(w)"/>,{" "}
                    <M x="\nabla L(\alpha w) = \tfrac1\alpha \nabla L(w)"/>, <M x="w^{\top} \nabla L(w) = 0"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Scaling <M x="w"/> scales <M x="z_n - \mu"/> and <M x="\sigma"/> by <M x="\alpha"/>, so <M x="\hat z"/> does not change. Differentiating <M x="L(\alpha w) = L(w)"/> by <M x="w"/> gives{" "}
                    <M x="\alpha \nabla L(\alpha w) = \nabla L(w)"/>, and differentiating by <M x="\alpha"/> at <M x="\alpha = 1"/> gives the last statement.
                </p>} ko={<p>
                    <M x="w"/>에 <M x="\alpha"/>를 곱하면 <M x="z_n - \mu"/>와 <M x="\sigma"/>에도 <M x="\alpha"/>가 곱해지므로 <M x="\hat z"/>는 변하지 않는다. <M x="L(\alpha w) = L(w)"/>를{" "}
                    <M x="w"/>로 미분하면 <M x="\alpha \nabla L(\alpha w) = \nabla L(w)"/>이고, <M x="\alpha = 1"/>에서 <M x="\alpha"/>로 미분하면 마지막 식을 얻는다.
                </p>}/>
            </Proof>
            <T en={<>
                <p>
                    A step of SGD is orthogonal to <M x="w"/>, so <M x="\lVert w \rVert"/> grows, and the relative change of the weights decreases as <M x="1/\lVert w \rVert^2"/>. A large learning rate leads to larger weights and
                    then to smaller relative steps. Together with weight decay, this determines the effective learning rate of a normalized layer. The bias of the layer has no effect and can be omitted.
                </p>
                <p>
                    At test time the batch statistics are replaced by averages collected during training, so that the prediction for one input does not depend on others. The method fails for very small batches. With{" "}
                    <M x="B = 1"/> in a fully connected layer the standardized value is always 0. Ioffe and Szegedy motivate the method by the change of the input distribution of each layer during training. Santurkar et al.
                    (2018) present experiments against this explanation and attribute the effect to a smoother objective.
                </p>
            </>} ko={<>
                <p>
                    SGD의 step은 <M x="w"/>와 직교하므로 <M x="\lVert w \rVert"/>는 증가하고, weight의 상대적인 변화는 <M x="1/\lVert w \rVert^2"/>에 비례하여 작아진다. Learning rate가 크면 weight가 커지고, 그
                    결과 상대적인 step이 작아진다. Weight decay와 함께 이 관계가 normalization이 적용된 layer의 실질적인 learning rate를 정한다. 이 layer의 bias는 출력에 영향을 주지 않으므로 생략할 수 있다.
                </p>
                <p>
                    테스트할 때는 batch의 통계량 대신 학습 중에 구한 평균을 사용하여, 한 입력의 예측이 다른 입력에 의존하지 않게 한다. Batch가 매우 작으면 이 방법을 쓸 수 없다. Fully connected layer에서{" "}
                    <M x="B = 1"/>이면 표준화한 값이 항상 0이다. Ioffe와 Szegedy는 학습 중에 각 layer의 입력 분포가 변하는 것을 도입 이유로 들었다. Santurkar et al.(2018)은 이 설명에 반하는 실험을 제시하고, 목적함수가 더
                    매끄러워지는 것을 효과의 원인으로 보았다.
                </p>
            </>}/>
            <T en={<p>
                <strong>Growth of the gradient.</strong> Normalization fixes the forward sizes but not the backward ones. Yang et al. (2019) prove that in a deep ReLU network with batch normalization and no
                residual connections, the gradient norm grows exponentially toward the first layer. In the limit of a large batch and a large width its square is multiplied by <M x="\pi/(\pi - 1) \approx 1.47"/> per layer, and the norm by 1.21. The network of
                this page, with 40 layers of 32 units and a batch of 32, has a measured factor of 1.23 per layer between layers 30 and 10, averaged over 11 initializations.
            </p>} ko={<p>
                <strong>Gradient의 증가.</strong> Normalization은 순방향의 크기를 고정하지만 역방향의 크기는 고정하지 않는다. Yang et al.(2019)은 residual connection 없이 batch normalization을 사용하는 깊은 ReLU
                신경망에서 gradient norm이 첫 layer 쪽으로 지수적으로 커진다는 것을 증명했다. Batch size와 width가 충분히 큰 극한에서는 layer마다 norm의 제곱에 <M x="\pi/(\pi - 1) \approx 1.47"/>, norm에 1.21이 곱해진다. Layer가 40개, unit이 32개, batch
                size가 32인 이 페이지의 신경망에서 30번째와 10번째 layer 사이의 layer당 비율을 측정하면 초깃값 11개의 평균이 1.23이다.
            </p>}/>

            <h2>Layer Normalization</h2>
            <T en={<p>
                Layer normalization (Ba et al., 2016) applies the same formula to the <M x="n"/> units of a layer for one example, instead of the examples of a batch for one unit:
            </p>} ko={<p>
                Layer normalization(Ba et al., 2016)은 한 unit에 대한 batch의 example들이 아니라, 한 example에 대한 layer의 unit <M x="n"/>개에 같은 식을 적용한다.
            </p>}/>
            <Equation x="\operatorname{LN}(z)_i = \gamma_i\, \frac{z_i - \mu}{\sigma} + \beta_i, \qquad \mu = \frac1n \sum_{i=1}^{n} z_i, \quad \sigma^2 = \frac1n \sum_{i=1}^{n} (z_i - \mu)^2 + \epsilon" terms={[
                ["z_i", t("weighted sum of unit i for one example", "example 하나에 대한 i번째 unit의 가중합")],
                ["\\mu, \\sigma^2", t("new terms: mean and variance over the units of the layer", "새로 추가된 항. layer의 unit들에 대한 평균과 분산")],
                ["\\gamma_i, \\beta_i", t("learned scale and shift of unit i", "i번째 unit의 학습되는 scale과 shift")],
                ["n", t("number of units", "unit의 수")],
                ["\\epsilon", t("small positive constant", "작은 양의 상수")],
            ]}/>
            <T en={<p>
                The Jacobian has the same form with <M x="n"/> in place of <M x="B"/>. The output for an example does not depend on the batch, so training and test use the same computation, and batches of size 1 and sequences of variable length are
                possible. The <PageLink slug="transformer"/> uses it for this reason. RMSNorm (Zhang &amp; Sennrich, 2019) omits the mean and divides by <M x="\sqrt{\tfrac1n \sum_i z_i^2}"/>, which costs less. Layer
                normalization removes differences of scale between examples. It does not decorrelate them, whereas subtracting the batch mean does.
            </p>} ko={<p>
                Jacobian은 <M x="B"/> 대신 <M x="n"/>을 쓴 같은 형태이다. 한 example의 출력이 batch에 의존하지 않으므로 학습과 테스트의 계산이 같고, batch size가 1이거나 sequence의 길이가 다른 경우에도 사용할 수
                있다. <PageLink slug="transformer"/>가 이 방법을 쓰는 이유이다. RMSNorm(Zhang &amp; Sennrich, 2019)은 평균을 빼지 않고 <M x="\sqrt{\tfrac1n \sum_i z_i^2}"/>로 나누어 계산량을 줄인다. Layer
                normalization은 example 사이의 크기 차이를 없애지만 상관은 줄이지 않는다. Batch의 평균을 빼면 상관이 줄어든다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Mean cosine similarity between the weighted sums of different examples at initialization: 40 layers, 32 ReLU units, 32 examples, weight variance 2/n, median over 11 initializations", "표 1. 학습을 시작할 때 서로 다른 example의 가중합 사이의 평균 cosine similarity. Layer 40개, ReLU unit 32개, example 32개, weight의 분산 2/n이며 초깃값 11개의 median이다")}</caption>
                <thead><tr><th>layer</th><th>1</th><th>10</th><th>20</th><th>30</th><th>39</th></tr></thead>
                <tbody>
                    <tr><th>{t("no normalization", "normalization 없음")}</th><td>−0.01</td><td>0.88</td><td>0.97</td><td>0.98</td><td>0.99</td></tr>
                    <tr><th>layer normalization</th><td>−0.01</td><td>0.89</td><td>0.98</td><td>0.99</td><td>0.99</td></tr>
                    <tr><th>batch normalization</th><td>−0.01</td><td>0.30</td><td>0.30</td><td>0.33</td><td>0.35</td></tr>
                </tbody>
            </table>

            <h2>Residual Connections</h2>
            <T en={<p>
                He et al. (2016a) observed that adding layers to an already deep network with batch normalization increased even the training error, so the cause was not overfitting. The larger network could represent the smaller one by setting the additional layers to the
                identity, but the optimizer did not find such a solution. A residual connection makes the identity easy to represent, since it is obtained for <M x="F_l = 0"/>:
            </p>} ko={<p>
                He et al.(2016a)은 batch normalization을 사용하는 깊은 신경망에 layer를 추가하면 학습 오차까지 증가하는 현상을 관찰했다. 학습 오차가 증가했으므로 원인은 overfitting이 아니다. 추가한 layer를 항등 함수로 두면 큰 신경망이 작은 신경망을 표현할
                수 있지만, optimizer는 이러한 해를 찾지 못했다. Residual connection을 사용하면 <M x="F_l = 0"/>일 때 항등 함수가 되므로 이를 쉽게 표현할 수 있다.
            </p>}/>
            <Equation x="x_{l} = x_{l-1} + F_l(x_{l-1}), \qquad \frac{\partial x_n}{\partial x_0} = \prod_{l=n}^{1} (I + J_l), \qquad J_l = \frac{\partial F_l}{\partial x_{l-1}}" terms={[
                ["x_l", t("new term: signal after block l", "새로 추가된 항. l번째 block 이후의 신호")],
                ["F_l", t("new term: residual function, a small stack of layers whose output has the dimension of its input", "새로 추가된 항. residual function. 입력과 출력의 차원이 같은 몇 개의 layer")],
                ["J_l", t("new term: Jacobian of the residual function", "새로 추가된 항. residual function의 Jacobian")],
                ["I", t("identity matrix", "identity 행렬")],
                ["n", t("number of blocks", "block의 수")],
            ]}/>
            <Theorem title={t("expansion into paths; Veit et al., 2016", "경로로의 전개, Veit et al., 2016")}>
                <T en={<p>
                    <M x="\prod_{l=n}^{1}(I + J_l) = \sum_{S \subseteq \{1, \dots, n\}} \prod_{l \in S} J_l"/>, with the factors of each product in decreasing order of <M x="l"/>. The sum has <M x="2^n"/> terms,{" "}
                    <M x="\binom{n}{k}"/> of which contain <M x="k"/> factors. If <M x="\lVert J_l \rVert_2 \le c"/>, the terms with <M x="k"/> factors have a total norm of at most <M x="\binom{n}{k} c^k"/>.
                </p>} ko={<p>
                    <M x="\prod_{l=n}^{1}(I + J_l) = \sum_{S \subseteq \{1, \dots, n\}} \prod_{l \in S} J_l"/>이고, 각 곱의 인자는 <M x="l"/>이 감소하는 순서로 놓는다. 항은 모두 <M x="2^n"/>개이며, 인자가{" "}
                    <M x="k"/>개인 항은 <M x="\binom{n}{k}"/>개이다. <M x="\lVert J_l \rVert_2 \le c"/>이면 인자가 <M x="k"/>개인 항을 모두 더한 norm은 <M x="\binom{n}{k} c^k"/> 이하이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    For <M x="n = 1"/> the terms are <M x="I"/> and <M x="J_1"/>. Multiplying the expansion for <M x="n - 1"/> blocks from the left by <M x="I + J_n"/> yields every subset once without <M x="n"/> and once with{" "}
                    <M x="n"/>. The bound follows from the triangle inequality and <M x="\lVert AB \rVert_2 \le \lVert A \rVert_2 \lVert B \rVert_2"/>.
                </p>} ko={<p>
                    <M x="n = 1"/>이면 항은 <M x="I"/>와 <M x="J_1"/>이다. Block <M x="n - 1"/>개의 전개식 왼쪽에 <M x="I + J_n"/>을 곱하면 각 부분집합이 <M x="n"/>을 포함하지 않는 경우와 포함하는 경우로 한 번씩
                    나타난다. 상한은 삼각부등식과 <M x="\lVert AB \rVert_2 \le \lVert A \rVert_2 \lVert B \rVert_2"/>에서 나온다.
                </p>}/>
            </Proof>
            <Example title={t("three scalar blocks", "스칼라 block 세 개")}>
                <T en={<p>
                    For <M x="J = (0.1,\; 0.2,\; -0.3)"/> the product is <M x="1.1 \cdot 1.2 \cdot 0.7 = 0.924"/>. By the number of factors, the terms are <M x="1"/>, <M x="0.1 + 0.2 - 0.3 = 0"/>,{" "}
                    <M x="0.02 - 0.03 - 0.06 = -0.07"/> and <M x="-0.006"/>, with the sum <M x="0.924"/>. Without the residual connections the derivative would be the last term alone.
                </p>} ko={<p>
                    <M x="J = (0.1,\; 0.2,\; -0.3)"/>이면 곱은 <M x="1.1 \cdot 1.2 \cdot 0.7 = 0.924"/>이다. 인자의 수에 따라 항을 나누면 <M x="1"/>, <M x="0.1 + 0.2 - 0.3 = 0"/>,{" "}
                    <M x="0.02 - 0.03 - 0.06 = -0.07"/>, <M x="-0.006"/>이고 합은 <M x="0.924"/>이다. Residual connection이 없으면 미분은 마지막 항뿐이다.
                </p>}/>
            </Example>
            <T en={<p>
                One term is the identity, so the gradient reaches the first block without passing through a weight matrix. The bounds <M x="\binom{n}{k} c^k"/>, divided by their sum <M x="(1 + c)^n"/>, form a binomial distribution with mean{" "}
                <M x="nc/(1 + c)"/>. For <M x="n = 50"/> and <M x="c = 0.1"/> this is 4.5: short paths dominate. Veit et al. measured in a network with 110 layers that most of the gradient comes from paths that are 10 to 34 layers deep.
            </p>} ko={<p>
                항 하나가 identity이므로 gradient는 weight 행렬을 거치지 않고 첫 block에 도달할 수 있다. 상한 <M x="\binom{n}{k} c^k"/>을 그 합 <M x="(1 + c)^n"/>으로 나누면 평균이{" "}
                <M x="nc/(1 + c)"/>인 이항분포가 된다. <M x="n = 50"/>, <M x="c = 0.1"/>이면 평균은 4.5이므로 짧은 경로의 비중이 크다. Veit et al.은 layer가 110개인 신경망에서 gradient의 대부분이 layer 10개에서 34개를 지나는
                경로에서 온다고 측정했다.
            </p>}/>
            <h3>{t("Residual Connections Need Normalization", "Residual connection과 normalization의 결합")}</h3>
            <T en={<p>
                The identity term prevents the gradient from vanishing but not from growing. In the pre-activation form (He et al., 2016b) the block is <M x="z^{(l)} = z^{(l-1)} + W^{(l)} \phi(\operatorname{norm}(z^{(l-1)}))"/>. Let{" "}
                <M x="q_l"/> be the variance of <M x="z^{(l)}"/> and <M x="\operatorname{Var}(w) = 2/n"/>. The two summands are uncorrelated because the weights have mean 0, so their variances add:
            </p>} ko={<p>
                Identity 항이 있으면 gradient가 사라지지는 않지만 커질 수 있다. Pre-activation 형태(He et al., 2016b)의 block은 <M x="z^{(l)} = z^{(l-1)} + W^{(l)} \phi(\operatorname{norm}(z^{(l-1)}))"/>이다.{" "}
                <M x="q_l"/>을 <M x="z^{(l)}"/>의 분산이라 하고 <M x="\operatorname{Var}(w) = 2/n"/>이라 하자. Weight의 평균이 0이어서 두 항은 상관이 없으므로 분산이 더해진다.
            </p>}/>
            <Equation x="\text{without norm:}\;\; q_l = q_{l-1} + q_{l-1} = 2^{\,l-1} q_1, \qquad \text{with norm:}\;\; q_l = q_{l-1} + 1 = q_1 + (l - 1)" terms={[
                ["q_l", t("new term: variance of the signal at layer l", "새로 추가된 항. layer l에서 신호의 분산")],
                ["l", t("index of the layer", "layer의 번호")],
            ]}/>
            <T en={<p>
                Without normalization, the variance of the residual branch equals that of its input, and the sum doubles at every layer. With normalization, the branch always adds variance 1. The gradient follows the same pattern. Its branch is divided by the standard
                deviation <M x="\sqrt{q_{l-1}}"/>, so its square grows by the factor <M x="1 + 1/q_{l-1}"/> per block. The product over the blocks is{" "}
                <M x="\prod_{l} \frac{q_{l-1} + 1}{q_{l-1}} = \frac{q_L}{q_1}"/>, which is linear and not exponential in the depth. De and Smith (2020) describe this effect: normalization reduces the residual branch relative to the identity by a factor of order{" "}
                <M x="\sqrt{l}"/>.
            </p>} ko={<p>
                Normalization이 없으면 residual function의 출력과 입력의 분산이 같으므로, 합의 분산은 layer마다 두 배가 된다. Normalization이 있으면 항상 1이 더해진다. Gradient도 같은 방식으로 변한다. Residual function을 지나는 부분이 표준편차{" "}
                <M x="\sqrt{q_{l-1}}"/>로 나누어지므로, gradient의 제곱은 block마다 <M x="1 + 1/q_{l-1}"/>배가 된다. 모든 block에 대해 곱하면{" "}
                <M x="\prod_{l} \frac{q_{l-1} + 1}{q_{l-1}} = \frac{q_L}{q_1}"/>이며, 이는 depth에 대해 지수적이 아니라 선형으로 증가한다. De와 Smith(2020)는 normalization이 identity에 비해 residual function의 비중을{" "}
                <M x="\sqrt{l}"/> 정도의 비율로 줄인다고 이 효과를 설명했다.
            </p>}/>

            <Algorithm code={`def block(z, W, γ, β, stored, training):
    # z: one row per example, one column per unit
    if batch normalization:
        μ, σ² ← mean, variance of every column of z   # 1
        if training: update the stored averages with μ, σ²
        else: μ, σ² ← stored averages                 # 2
    if layer normalization:
        μ, σ² ← mean, variance of every row of z      # 3
    ẑ ← (z - μ) / √(σ² + ε)
    return z + φ(γ ẑ + β) Wᵀ                           # 4

def network(x):
    z ← x W1ᵀ + b1
    for each block: z ← block(z, ...)
    return output layer applied to φ(norm(z))         # 5`} steps={[
                {en: <><M x="O(Bn)"/> operations, compared with <M x="O(Bn^2)"/> for the matrix product.</>, ko: <>연산 수는 <M x="O(Bn)"/>이고 행렬곱은 <M x="O(Bn^2)"/>이다.</>},
                {en: <>Training and test compute different functions. A program that omits this case gives predictions that depend on the batch.</>,
                    ko: <>학습과 테스트에서 계산하는 함수가 다르다. 이 구분을 빠뜨리면 예측이 batch에 따라 달라진다.</>},
                {en: <>No stored statistics are required.</>, ko: <>저장할 통계량이 없다.</>},
                {en: <>The addition is applied to the signal before normalization, so the path along the additions contains neither a weight matrix nor a normalization.</>,
                    ko: <>Normalization 이전의 신호에 더하므로, 덧셈만 따라가는 경로에는 weight 행렬도 normalization도 없다.</>},
                {en: <>The sum has a variance of order <M x="L"/>. A last normalization returns it to 1 before the output layer.</>,
                    ko: <>합의 분산은 <M x="L"/>에 비례한다. 출력 layer 앞의 마지막 normalization이 이를 다시 1로 만든다.</>},
            ]}/>
            <T en={<p>
                The constant <M x="\epsilon"/> prevents the division by 0 when all values are equal. If the variance is not much larger than <M x="\epsilon"/>, the output is smaller than 1 in rms and the invariance to the scale of the weights is lost. In 16-bit precision the sum
                of squares can overflow, so the statistics are computed with 32 bits.
            </p>} ko={<p>
                상수 <M x="\epsilon"/>은 모든 값이 같을 때 0으로 나누는 것을 막는다. 분산이 <M x="\epsilon"/>보다 충분히 크지 않으면 출력의 rms가 1보다 작아지고, weight의 크기에 대한 불변성도 성립하지 않는다. 16-bit
                정밀도에서는 제곱의 합이 overflow할 수 있으므로 통계량은 32-bit로 계산한다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                The figure shows all hidden layers of one network, first at initialization. Start with <M x="\operatorname{Var}(w) = 1/n"/> and 40 layers: the weighted sums fade toward the right and the gradients toward the left. Then set 2, add batch normalization
                and observe the growth of the gradient, and add the residual connection. Table 2 lists the sizes for the same settings.
            </p>} ko={<p>
                그림은 한 신경망의 모든 hidden layer를 나타내며, 처음에는 initialization 직후의 상태이다. Layer 40개와 <M x="\operatorname{Var}(w) = 1/n"/>에서 시작하면 가중합은 오른쪽으로, gradient는 왼쪽으로 갈수록 작아진다. 다음으로 분산을{" "}
                <M x="2/n"/>로 바꾸고, batch normalization을 추가하여 gradient가 커지는 것을 확인한 뒤, residual connection을 추가한다. 표 2는 같은 설정에서 측정한 크기이다.
            </p>}/>
            <NormalizationLab/>
            <table>
                <caption>{t("Table 2. Rms of the weighted sums and of the derivatives of the loss of each example at initialization, and training loss after 300 steps of Adam (η = 0.001, batch size 32). 40 layers of 32 units. Medians over 11 initializations for the rms and 5 for the loss. Without other remark the variance is 2/n and the activation function ReLU", "표 2. Initialization 직후의 가중합의 rms와 example별 loss에 대한 미분의 rms, 그리고 Adam으로 300 step 학습한 뒤의 loss(η = 0.001, batch size 32). Layer는 40개, unit은 32개이다. Rms는 초깃값 11개, loss는 5개의 median이다. 따로 적지 않으면 분산은 2/n, activation function은 ReLU이다")}</caption>
                <thead>
                    <tr><th rowSpan={2}/><th colSpan={2}>rms(<M x="z"/>), layer</th><th colSpan={2}>rms(<M x="\delta"/>), layer</th><th rowSpan={2}>loss</th></tr>
                    <tr><th>1</th><th>39</th><th>1</th><th>39</th></tr>
                </thead>
                <tbody>
                    <tr><th><M x="1/n"/></th><td>0.92</td><td>2.6·10⁻⁷</td><td>3.9·10⁻⁸</td><td>0.064</td><td>0.0017</td></tr>
                    <tr><th><M x="2/n"/></th><td>1.3</td><td>0.20</td><td>0.029</td><td>0.094</td><td>0.0010</td></tr>
                    <tr><th><M x="3/n"/></th><td>1.6</td><td>530</td><td>9.2·10⁴</td><td>100</td><td>0.12</td></tr>
                    <tr><th>tanh, <M x="1/n"/></th><td>0.92</td><td>0.078</td><td>0.015</td><td>0.099</td><td>0.0045</td></tr>
                    <tr><th>batch norm</th><td>1.3</td><td>1.0</td><td>2300</td><td>0.20</td><td>0.18</td></tr>
                    <tr><th>layer norm</th><td>1.3</td><td>0.94</td><td>0.090</td><td>0.16</td><td>0.063</td></tr>
                    <tr><th>residual</th><td>1.3</td><td>3.1·10⁵</td><td>1.6·10¹⁰</td><td>3.7·10⁴</td><td>2.3·10⁴</td></tr>
                    <tr><th>residual, batch norm</th><td>1.3</td><td>6.4</td><td>1.2</td><td>0.027</td><td>0.0032</td></tr>
                    <tr><th>residual, layer norm</th><td>1.3</td><td>6.0</td><td>0.54</td><td>0.023</td><td>1.2·10⁻⁴</td></tr>
                </tbody>
            </table>
            <T en={<>
                <p>
                    A model that always predicts the mean has the loss 0.17. Batch normalization alone does not improve on it at this depth, and neither does the residual connection alone. The combination trains, as the analysis predicts. With the residual connection and a normalization, the rms of <M x="z"/> at layer 39 is close to{" "}
                    <M x="\sqrt{1.3^2 + 38} \approx 6.3"/>.
                </p>
                <p>
                    The first row shows a limit of the argument. The gradient of the first layer is <M x="10^{-8}"/>, and the network nevertheless trains, because Adam divides each gradient by its own magnitude. The
                    variance <M x="1/n"/> remains unreliable: over the five initializations its final loss was between 0.0010 and 0.10, and with <M x="2/n"/> between 0.0007 and 0.0019.
                </p>
            </>} ko={<>
                <p>
                    항상 평균을 예측하는 모델의 loss는 0.17이다. 이 depth에서 batch normalization만 사용하거나 residual connection만 사용하면 이보다 나아지지 않는다. 두 가지를 결합하면 분석에서 예상한 대로 학습이 된다. Residual connection과
                    normalization을 함께 쓰면 39번째 layer에서 <M x="z"/>의 rms는 <M x="\sqrt{1.3^2 + 38} \approx 6.3"/>에 가깝다.
                </p>
                <p>
                    첫 행은 이 논의의 한계를 보여 준다. 첫 layer의 gradient가 <M x="10^{-8}"/> 정도인데도 신경망은 학습된다. Adam이 gradient를 그 크기로 나누기 때문이다. 그러나 분산이 <M x="1/n"/>이면 결과가 일정하지 않다. 초깃값
                    다섯 개에서 마지막 loss는 0.0010과 0.10 사이였고, <M x="2/n"/>에서는 0.0007과 0.0019 사이였다.
                </p>
            </>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Assumption of independence.</strong> The propagation of the variance holds at initialization. After the first steps the weights depend on each other and on the data, and only normalization still controls the size.</li>
                <li><strong>Independent gradients.</strong> The backward condition treats <M x="\delta^{(l+1)}"/> as independent of <M x="W^{(l+1)}"/>. This is justified in the limit of large width and only approximately for 32 units.</li>
                <li><strong>Dependence on the batch.</strong> Batch normalization computes different functions in training and test. If the data at test time have another distribution, or if the batches in training are small, the stored averages are not adequate.</li>
                <li><strong>Size and information.</strong> A gradient of appropriate size need not be informative. Balduzzi et al. (2017) show that in deep networks without residual connections the gradients for neighboring inputs become uncorrelated, which the rms does not
                    show.</li>
                <li><strong>Dimensions.</strong> The identity requires input and output of equal dimension. Where the width changes, a linear map replaces it and the path without weights is interrupted. The first layer of the network on this page is such a case.</li>
            </ul>} ko={<ul>
                <li><strong>독립성 가정.</strong> 분산의 전파에 관한 결과는 학습을 시작할 때 성립한다. 몇 step이 지나면 weight가 서로, 그리고 데이터에 의존하게 되며, 이후에는 normalization만이 크기를 조절한다.</li>
                <li><strong>Gradient의 독립성.</strong> 역방향의 조건은 <M x="\delta^{(l+1)}"/>이 <M x="W^{(l+1)}"/>과 독립이라고 가정한다. 이 가정은 width가 매우 큰 극한에서 정당화되며, unit이 32개이면 근사이다.</li>
                <li><strong>Batch에 대한 의존.</strong> Batch normalization은 학습과 테스트에서 다른 함수를 계산한다. 테스트 데이터의 분포가 다르거나 학습할 때 batch가 작으면 저장한 평균이 적절하지 않다.</li>
                <li><strong>크기와 정보.</strong> Gradient의 크기가 적절하더라도 유용한 정보를 담고 있다고 할 수는 없다. Balduzzi et al.(2017)은 residual connection이 없는 깊은 신경망에서 가까운 입력에 대한 gradient끼리 상관이 없어짐을
                    보였다. 이 현상은 rms에 나타나지 않는다.</li>
                <li><strong>차원.</strong> Identity를 더하려면 입력과 출력의 차원이 같아야 한다. Width가 바뀌는 곳에서는 선형 변환을 대신 사용하며, weight를 거치지 않는 경로가 끊어진다. 이 페이지에서 사용한 신경망의 첫 layer가 이에 해당한다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/foundations/mlp.py", code: python}, {path: "document/src/engine/mlp.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>X. Glorot, Y. Bengio, <a href="https://proceedings.mlr.press/v9/glorot10a.html">Understanding the difficulty of training deep feedforward neural networks</a>, AISTATS, 2010.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1502.01852">Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification</a>, ICCV, 2015a.</li>
                <li>S. Ioffe, C. Szegedy, <a href="https://arxiv.org/abs/1502.03167">Batch Normalization: Accelerating Deep Network Training by Reducing Internal Covariate Shift</a>, ICML, 2015.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, CVPR, 2016a.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1603.05027">Identity Mappings in Deep Residual Networks</a>, ECCV, 2016b.</li>
                <li>A. Veit, M. Wilber, S. Belongie, <a href="https://arxiv.org/abs/1605.06431">Residual Networks Behave Like Ensembles of Relatively Shallow Networks</a>, NIPS, 2016.</li>
                <li>J. L. Ba, J. R. Kiros, G. E. Hinton, <a href="https://arxiv.org/abs/1607.06450">Layer Normalization</a>, 2016.</li>
                <li>D. Balduzzi et al., <a href="https://arxiv.org/abs/1702.08591">The Shattered Gradients Problem: If resnets are the answer, then what is the question?</a>, ICML, 2017.</li>
                <li>B. Hanin, <a href="https://arxiv.org/abs/1801.03744">Which Neural Net Architectures Give Rise To Exploding and Vanishing Gradients?</a>, NeurIPS, 2018.</li>
                <li>S. Santurkar, D. Tsipras, A. Ilyas, A. Madry, <a href="https://arxiv.org/abs/1805.11604">How Does Batch Normalization Help Optimization?</a>, NeurIPS, 2018.</li>
                <li>G. Yang, J. Pennington, V. Rao, J. Sohl-Dickstein, S. S. Schoenholz, <a href="https://arxiv.org/abs/1902.08129">A Mean Field Theory of Batch Normalization</a>, ICLR, 2019.</li>
                <li>B. Zhang, R. Sennrich, <a href="https://arxiv.org/abs/1910.07467">Root Mean Square Layer Normalization</a>, NeurIPS, 2019.</li>
                <li>S. De, S. L. Smith, <a href="https://arxiv.org/abs/2002.10444">Batch Normalization Biases Residual Blocks Towards the Identity Function in Deep Networks</a>, NeurIPS, 2020.</li>
                <li>Y. Cho, L. K. Saul, <a href="https://papers.nips.cc/paper/3628-kernel-methods-for-deep-learning">Kernel Methods for Deep Learning</a>, NIPS, 2009.</li>
            </ul>
        </>
    )
}

export default Normalization
