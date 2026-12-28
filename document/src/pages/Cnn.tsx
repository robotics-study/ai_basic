import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import CnnLab from "../views/CnnLab"
import python from "../../../python/ai/vision/cnn.py?raw"
import typescript from "../engine/cnn.ts?raw"

const Cnn = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A convolutional neural network (CNN) is a feedforward network in which at least one layer computes a discrete
                convolution instead of a general matrix product (LeCun et al., 1998). This page derives convolution and pooling, their gradients
                and the receptive field, and applies the results to a network with 9,098 parameters trained on MNIST, which attains an
                accuracy of 98.4% on the 10,000 test images. The fully connected layer, the cross-entropy and backpropagation are assumed as
                derived in the section on foundations.
            </p>} ko={<p>
                CNN(convolutional neural network)은 하나 이상의 layer에서 일반적인 행렬곱 대신 이산 convolution을 계산하는 feedforward
                신경망이다(LeCun et al., 1998). 이 페이지에서는 convolution과 pooling, 두 연산의 gradient, receptive field를 유도한다. 결과는
                MNIST로 학습한 파라미터 9,098개의 신경망에서 확인하며, 이 신경망의 정확도는 테스트 이미지 10,000장에서 98.4%이다. Fully connected
                layer, cross-entropy, backpropagation은 Foundations의 페이지에서 유도한 결과를 사용한다.
            </p>}/>

            <h2>{t("Image Classification", "Image classification")}</h2>
            <T en={<>
                <p>
                    A greyscale image of 28×28 pixels is a vector <M x="x \in \mathbb{R}^{784}"/>. A data set of <M x="N"/> pairs{" "}
                    <M x="(x^{(n)}, y^{(n)})"/> is given, where <M x="y^{(n)} \in \{0, \dots, 9\}"/> is the label, the digit shown in the image.
                    The pairs are assumed to be independent samples of one unknown distribution. The task is to find a function that assigns the correct
                    label to a new image drawn from the same distribution.
                </p>
                <p>
                    No explicit rule from pixel values to digits is known. The function is therefore chosen from a family{" "}
                    <M x="f_\theta"/> with adjustable parameters <M x="\theta"/>. Learning means the selection of <M x="\theta"/> by minimizing a
                    measure of error on the given pairs. The measure of error on this page is the cross-entropy. The question is which family of functions suits images.
                </p>
            </>} ko={<>
                <p>
                    28×28 픽셀의 grayscale 이미지는 벡터 <M x="x \in \mathbb{R}^{784}"/>이다. <M x="N"/>개의 쌍{" "}
                    <M x="(x^{(n)}, y^{(n)})"/>으로 이루어진 dataset이 주어진다. <M x="y^{(n)} \in \{0, \dots, 9\}"/>은 이미지에 적힌 숫자를
                    나타내는 label이다. 모든 쌍은 알려지지 않은 하나의 분포에서 독립적으로 추출된 sample이라고 가정한다. 구하려는 것은 같은
                    분포에서 새로 추출한 이미지에 올바른 label을 부여하는 함수이다.
                </p>
                <p>
                    픽셀 값에서 숫자를 정하는 명시적인 규칙은 알려져 있지 않다. 따라서 조정 가능한 파라미터 <M x="\theta"/>를 갖는 함수의 집합{" "}
                    <M x="f_\theta"/>를 정하고 그 안에서 함수를 고른다. 주어진 쌍에 대한 오차를 최소화하여 <M x="\theta"/>를 정하는 과정을
                    학습이라고 한다. 이 페이지에서는 오차의 척도로 cross-entropy를 사용하며, 이미지에 적합한 함수의 집합이 무엇인지를 다룬다.
                </p>
            </>}/>

            <h2>{t("Layers, Loss and Backpropagation", "Layer, loss, backpropagation")}</h2>
            <T en={<p>
                The following results are used below. A fully connected layer multiplies its input by a matrix, adds a bias and applies an activation function to each
                component (<PageLink slug="mlp"/>). The last layer computes one score per class without an activation function. The softmax converts the scores into probabilities, and the
                loss is the cross-entropy, which follows from maximum likelihood (<PageLink slug="linear-models"/>). Its derivatives by all parameters are obtained by one pass in the reverse direction
                (<PageLink slug="backpropagation"/>):
            </p>} ko={<p>
                아래에서 사용하는 결과는 다음과 같다. Fully connected layer는 입력에 행렬을 곱하고 bias를 더한 뒤 성분마다 activation function을 적용한다(<PageLink slug="mlp"/>). 마지막 layer는
                activation function 없이 class마다 score 하나를 계산한다. Softmax는 score를 확률로 바꾸고, loss는 maximum likelihood에서 유도되는 cross-entropy이다(<PageLink slug="linear-models"/>). 모든 파라미터에 대한 미분은
                반대 방향으로 한 번 계산하여 얻는다(<PageLink slug="backpropagation"/>).
            </p>}/>
            <Equation x="\begin{gathered} z^{(l)} = W^{(l)} a^{(l-1)} + b^{(l)}, \qquad a^{(l)} = \varphi\big(z^{(l)}\big), \qquad p_j = \frac{e^{z_j}}{\sum_i e^{z_i}}, \qquad L = -\log p_y \\ \frac{\partial L}{\partial z_j} = p_j - \mathbb{1}[j = y], \qquad \delta^{(l)} = \varphi'\big(z^{(l)}\big) \odot \big(W^{(l+1)}\big)^{\!\top} \delta^{(l+1)}, \qquad \frac{\partial L}{\partial W^{(l)}} = \delta^{(l)} \big(a^{(l-1)}\big)^{\!\top} \end{gathered}" terms={[
                ["z^{(l)}, a^{(l)}", t("weighted sums and activations of layer l, with a⁽⁰⁾ = x", "l번째 layer의 가중합과 activation. a⁽⁰⁾ = x")],
                ["W^{(l)}, b^{(l)}", t("weights and biases of layer l", "l번째 layer의 weight와 bias")],
                ["\\varphi", t("activation function, on this page the ReLU max(0, z)", "activation function. 이 페이지에서는 ReLU max(0, z)")],
                ["z_j, p_j", t("score and predicted probability of class j", "class j의 score와 예측 확률")],
                ["y", t("label of the image", "이미지의 label")],
                ["L", t("cross-entropy loss of one image. For the uniform prediction over 10 classes it is log 10 = 2.303", "이미지 한 장의 cross-entropy loss. 10개 class에 대한 균등한 예측에서는 log 10 = 2.303")],
                ["\\delta^{(l)}", t("derivative of the loss with respect to the weighted sums of layer l", "l번째 layer의 가중합에 대한 loss의 미분")],
                ["\\mathbb{1}[j = y]", t("indicator, 1 if j = y and 0 otherwise", "indicator function. j = y이면 1, 그렇지 않으면 0")],
                ["\\odot", t("element-wise product", "element-wise product")],
            ]}/>

            <h2>{t("Parameter Sharing and Local Connectivity", "Parameter sharing과 local connectivity")}</h2>
            <T en={<p>
                Consider a layer that maps a 28×28 image to 8 maps of the same size. A fully connected layer requires{" "}
                <M x="784 \times 6272 + 6272 = 4{,}923{,}520"/> parameters. A convolutional layer with 3×3 kernels requires{" "}
                <M x="8 \times (3 \times 3 + 1) = 80"/>. The reduction follows from two constraints. Under local connectivity, each output
                depends only on a 3×3 neighborhood of the input. Under parameter sharing, all spatial positions use the same weights, which form the
                kernel. Both constraints encode assumptions about images: nearby pixels are strongly correlated, and the statistics of local patterns
                do not depend on position.
            </p>} ko={<p>
                28×28 이미지를 같은 크기의 map 8개로 변환하는 layer를 생각하자. Fully connected layer에는{" "}
                <M x="784 \times 6272 + 6272 = 4{,}923{,}520"/>개의 파라미터가 필요하다. 3×3 kernel을 쓰는 convolutional layer에는{" "}
                <M x="8 \times (3 \times 3 + 1) = 80"/>개가 필요하다. 이 차이는 두 가지 제약에서 나온다. Local connectivity는 각 출력이
                입력의 3×3 이웃에만 의존한다는 제약이고, parameter sharing은 모든 위치가 같은 weight를 사용한다는 제약이다. 공유하는 weight의 묶음을
                kernel이라고 한다. 두 제약은 이미지에 대한 가정을 나타낸다. 인접한 픽셀은 상관이 크며, 국소 패턴의 통계적 성질은 위치에 의존하지
                않는다는 가정이다.
            </p>}/>

            <h2>Convolution</h2>
            <T en={<p>For an input with <M x="C"/> maps, a layer with 3×3 kernels, unit stride and zero padding computes</p>}
               ko={<p>입력 map이 <M x="C"/>개일 때, 3×3 kernel, stride 1, zero padding을 쓰는 layer는 다음을 계산한다.</p>}/>
            <Equation x="z_{o,r,c} = b_o + \sum_{i=1}^{C} \sum_{u=-1}^{1} \sum_{v=-1}^{1} w_{o,i,u,v}\; x_{i,\,r+u,\,c+v}" terms={[
                ["z_{o,r,c}", t("output of kernel o at row r, column c, before the activation function", "o번 kernel의 r행 c열 출력. activation function을 적용하기 전의 값")],
                ["x_{i,r,c}", t("input map i at row r, column c, defined as 0 outside the image", "i번 입력 map의 r행 c열 값. 이미지 바깥에서는 0으로 정의한다")],
                ["w_{o,i,u,v}", t("weight of kernel o for input map i at offset (u, v)", "o번 kernel이 i번 입력 map의 offset (u, v)에 적용하는 weight")],
                ["b_o", t("bias of kernel o", "o번 kernel의 bias")],
                ["C", t("number of input maps", "입력 map의 개수")],
                ["u, v", t("row and column offsets within the kernel", "kernel 내부의 행, 열 offset")],
            ]}/>
            <T en={<p>
                The output of one kernel over all positions is called a feature map. A color image has three input maps, one per color
                channel, and each kernel then has separate weights for each of them. The equation is a special case of a fully connected layer in which
                most weights are 0 and the remaining ones are shared, so the results on backpropagation apply to it. The number of
                parameters with <M x="C'"/> kernels of size <M x="k \times k"/> is <M x="C'(Ck^2 + 1)"/> and does not depend on the size of the image.
                Each feature map is passed through the ReLU.
            </p>} ko={<p>
                Kernel 하나를 모든 위치에 적용한 출력을 feature map이라고 한다. 컬러 이미지는 color channel마다 하나씩 입력 map이 세 개이며,
                각 kernel은 입력 map마다 별도의 weight를 갖는다. 위 식은 대부분의 weight가 0이고 나머지가 공유되는 fully connected layer의 특수한
                경우이므로 backpropagation의 결과가 그대로 적용된다. 크기가 <M x="k \times k"/>인 kernel이 <M x="C'"/>개일 때 파라미터 수는{" "}
                <M x="C'(Ck^2 + 1)"/>이며 이미지의 크기와 무관하다. 각 feature map에는 ReLU를 적용한다.
            </p>}/>
            <Definition title={t("convolution and cross-correlation in one dimension", "일차원 convolution과 cross-correlation")}>
                <Equation x="(h * x)[r] = \sum_{u} h[u]\, x[r - u], \qquad (w \star x)[r] = \sum_{u} w[u]\, x[r + u]" terms={[
                    ["h * x", t("convolution of h and x", "h와 x의 convolution")],
                    ["w \\star x", t("cross-correlation of w and x", "w와 x의 cross-correlation")],
                    ["r", t("output position, an integer", "출력 위치. 정수")],
                    ["u", t("summation index over all integers. The kernels h and w are 0 outside a finite interval", "모든 정수에 대한 합의 index. kernel h와 w는 유한한 구간 밖에서 0이다")],
                ]}/>
            </Definition>
            <T en={<p>
                The two operations differ only in the orientation of the kernel: substituting <M x="u \to -u"/> shows that{" "}
                <M x="w \star x = h * x"/> with <M x="h[u] = w[-u]"/>. In the terminology of signal processing, the layer above computes a
                cross-correlation. The set of functions it can represent is the same in both conventions, because the kernel is learned and
                training can produce the reflected kernel. The distinction matters when weights are exchanged between libraries and in the backward pass, where the
                reflected kernel appears.
            </p>} ko={<p>
                두 연산은 kernel의 방향만 다르다. <M x="u \to -u"/>로 치환하면 <M x="h[u] = w[-u]"/>일 때{" "}
                <M x="w \star x = h * x"/>임을 알 수 있다. 신호 처리의 용어로는 위 layer가 계산하는 것이 cross-correlation이다. Kernel은
                학습으로 정해지고 뒤집힌 kernel도 학습될 수 있으므로, 두 정의에서 표현할 수 있는 함수의 집합은 같다. 이 구별은 서로 다른 library
                사이에서 weight를 옮길 때와, 뒤집힌 kernel이 나타나는 backward pass에서 중요하다.
            </p>}/>
            <T en={<p>
                Parameter sharing can also be derived from a symmetry requirement. Let <M x="T_a"/> denote translation,{" "}
                <M x="(T_a x)[r] = x[r - a]"/>. A map <M x="\Phi"/> is called translation equivariant if{" "}
                <M x="\Phi(T_a x) = T_a \Phi(x)"/> for every <M x="a"/>: a translated input produces the same output, translated by the same amount.
            </p>} ko={<p>
                Parameter sharing은 대칭성에 대한 요구에서 유도할 수도 있다. 평행이동 <M x="T_a"/>를 <M x="(T_a x)[r] = x[r - a]"/>로
                정의하자. 모든 <M x="a"/>에 대해 <M x="\Phi(T_a x) = T_a \Phi(x)"/>이면 <M x="\Phi"/>가 translation equivariant하다고
                한다. 입력을 평행이동하면 같은 출력이 같은 양만큼 평행이동하여 나온다는 뜻이다.
            </p>}/>
            <Theorem title={t("convolution and translation equivariance", "convolution과 translation equivariance")}>
                <T en={<p>
                    Let <M x="\Phi"/> be a linear map on signals over the integers (or over the plane grid) that are nonzero at finitely many positions. Then{" "}
                    <M x="\Phi"/> is translation equivariant if and only if it is a convolution, <M x="\Phi(x) = h * x"/>, with{" "}
                    <M x="h = \Phi(e_0)"/>, where <M x="e_0"/> is 1 at position 0 and 0 elsewhere.
                </p>} ko={<p>
                    <M x="\Phi"/>를 유한개의 위치에서만 0이 아닌 정수 격자(또는 평면 격자) 위의 신호에 대한 선형 사상이라 하자.{" "}
                    <M x="\Phi"/>가 translation equivariant할 필요충분조건은 convolution <M x="\Phi(x) = h * x"/>로 표현되는 것이다. 이때{" "}
                    <M x="h = \Phi(e_0)"/>이고, <M x="e_0"/>은 위치 0에서 1, 나머지 위치에서 0인 신호이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<>
                    <p>
                        <strong>Convolutions are equivariant.</strong>{" "}
                        <M x="(h * T_a x)[r] = \sum_u h[u]\, x[(r - u) - a] = \sum_u h[u]\, x[(r - a) - u] = (h * x)[r - a]"/>, which is{" "}
                        <M x="T_a(h * x)"/> at position <M x="r"/>.
                    </p>
                    <p>
                        <strong>Equivariant linear maps are convolutions.</strong> Every admissible signal is the finite sum{" "}
                        <M x="x = \sum_s x[s]\, T_s e_0"/>. Linearity and then equivariance give{" "}
                        <M x="\Phi(x) = \sum_s x[s]\, \Phi(T_s e_0) = \sum_s x[s]\, T_s h"/>. At position <M x="r"/> this is{" "}
                        <M x="\sum_s x[s]\, h[r - s]"/>, and the substitution <M x="u = r - s"/> gives <M x="(h * x)[r]"/>. For images the
                        positions are pairs of integers and the argument is unchanged.
                    </p>
                </>} ko={<>
                    <p>
                        <strong>Convolution은 equivariant하다.</strong>{" "}
                        <M x="(h * T_a x)[r] = \sum_u h[u]\, x[(r - u) - a] = \sum_u h[u]\, x[(r - a) - u] = (h * x)[r - a]"/>이고, 이는 위치{" "}
                        <M x="r"/>에서 <M x="T_a(h * x)"/>의 값이다.
                    </p>
                    <p>
                        <strong>Equivariant한 선형 사상은 convolution이다.</strong> 조건을 만족하는 모든 신호는 유한합{" "}
                        <M x="x = \sum_s x[s]\, T_s e_0"/>으로 쓸 수 있다. 선형성과 equivariance를 차례로 적용하면{" "}
                        <M x="\Phi(x) = \sum_s x[s]\, \Phi(T_s e_0) = \sum_s x[s]\, T_s h"/>이다. 위치 <M x="r"/>에서의 값은{" "}
                        <M x="\sum_s x[s]\, h[r - s]"/>이고, <M x="u = r - s"/>로 치환하면 <M x="(h * x)[r]"/>이 된다. 이미지에서는 위치가 정수의
                        쌍이며 논증은 같다.
                    </p>
                </>}/>
            </Proof>
            <T en={<p>
                A bias that is equal at all positions and an activation function applied to each component also commute with translation, so a stack
                of convolutional layers is translation equivariant. The theorem concerns an unbounded grid. In a finite image the
                property holds only for units whose region does not reach the zero-padded border.
            </p>} ko={<p>
                모든 위치에서 같은 bias와 성분마다 적용하는 activation function도 평행이동과 교환 가능하다. 따라서 convolutional layer를 여러 개
                쌓은 구조도 translation equivariant하다. 이 정리는 경계가 없는 격자에 대한 것이다. 유한한 이미지에서는 의존하는 영역이 zero padding을
                적용한 경계에 닿지 않는 unit에서만 이 성질이 성립한다.
            </p>}/>

            <h2>{t("Output Size, Stride and Padding", "출력 크기, stride, padding")}</h2>
            <T en={<p>
                Padding adds <M x="P"/> rows or columns of zeros on each side of the input. The stride <M x="s"/> is the distance between
                consecutive positions of the kernel (Dumoulin &amp; Visin, 2016). In one dimension the kernel starts at positions{" "}
                <M x="0, s, 2s, \dots"/> of the padded input, whose length is <M x="N + 2P"/>. The placement starting at{" "}
                <M x="ms"/> fits if <M x="ms + k \le N + 2P"/>. Counting the integers <M x="m \ge 0"/> that satisfy this condition gives the output size:
            </p>} ko={<p>
                Padding은 입력의 양쪽에 0으로 채운 행 또는 열을 <M x="P"/>개씩 추가한다. Stride <M x="s"/>는 연속한 kernel 위치 사이의
                간격이다(Dumoulin &amp; Visin, 2016). 일차원에서 kernel은 길이가 <M x="N + 2P"/>인 padding된 입력의 위치{" "}
                <M x="0, s, 2s, \dots"/>에서 시작한다. <M x="ms"/>에서 시작하는 kernel은 <M x="ms + k \le N + 2P"/>일 때 입력 안에 들어간다. 이
                조건을 만족하는 정수 <M x="m \ge 0"/>의 개수가 출력 크기이다.
            </p>}/>
            <Equation x="O = \left\lfloor \frac{N + 2P - k}{s} \right\rfloor + 1" terms={[
                ["O", t("output size in one dimension", "한 축에서의 출력 크기")],
                ["N", t("input size", "입력 크기")],
                ["P", t("padding on each side", "양쪽에 각각 추가하는 padding")],
                ["k", t("kernel size", "kernel 크기")],
                ["s", t("stride", "stride")],
            ]}/>
            <T en={<p>
                With unit stride and odd <M x="k"/>, the choice <M x="P = (k-1)/2"/> gives <M x="O = N"/>. The layers on this page use{" "}
                <M x="k = 3"/> and <M x="P = 1"/>, so 28 rows remain 28. Without padding the size would be 26, and each further layer would
                remove two more rows. If the division is not exact, the floor discards the last positions: <M x="N = 28"/>, <M x="P = 1"/>,{" "}
                <M x="k = 3"/>, <M x="s = 2"/> gives <M x="\lfloor 27/2 \rfloor + 1 = 14"/>, and the last padded row is not read.
            </p>} ko={<p>
                Stride가 1이고 <M x="k"/>가 홀수일 때 <M x="P = (k-1)/2"/>로 정하면 <M x="O = N"/>이다. 이 페이지의 layer는{" "}
                <M x="k = 3"/>, <M x="P = 1"/>을 사용하므로 28행이 28행으로 유지된다. Padding이 없으면 26행이 되고, layer를 추가할 때마다 두 행씩
                줄어든다. 나누어떨어지지 않으면 내림에 의해 마지막 위치가 버려진다. 예를 들어 <M x="N = 28"/>, <M x="P = 1"/>,{" "}
                <M x="k = 3"/>, <M x="s = 2"/>이면 <M x="\lfloor 27/2 \rfloor + 1 = 14"/>이고, 마지막 padding 행은 읽지 않는다.
            </p>}/>

            <h2>{t("Pooling and Receptive Field", "Pooling과 receptive field")}</h2>
            <T en={<>
                <p>
                    Max pooling replaces each non-overlapping 2×2 block by its maximum. It has no parameters. It halves the height and width, which reduces the
                    cost of later layers, and it reduces the sensitivity of the output to small translations, since a maximum that moves within its block leaves the
                    output unchanged.
                </p>
                <p>
                    Pooling with stride 2 is equivariant only to translations by multiples of 2. Consider the signal{" "}
                    <M x="(0, 1, 1, 0, 0, 0)"/>. Its blocks <M x="(0,1), (1,0), (0,0)"/> have the maxima <M x="(1, 1, 0)"/>. After a
                    translation by one position, <M x="(0, 0, 1, 1, 0, 0)"/> gives <M x="(0, 1, 0)"/>, which is not a translate of the first output. Zhang
                    (2019) analyses this effect as aliasing caused by subsampling.
                </p>
                <p>
                    The receptive field of a unit is the set of input pixels on which its value depends. Let <M x="J_{l-1}"/> be the distance, in
                    input pixels, between adjacent units of layer <M x="l-1"/>. A unit of layer <M x="l"/> reads <M x="k_l"/> adjacent units. The
                    first and the last of them are <M x="(k_l - 1) J_{l-1}"/> pixels apart, and each covers <M x="R_{l-1}"/> pixels. The union is
                    therefore wider than <M x="R_{l-1}"/> by exactly this distance:
                </p>
            </>} ko={<>
                <p>
                    Max pooling은 서로 겹치지 않는 2×2 블록을 각 블록의 최댓값으로 대체한다. 파라미터는 없다. 높이와 너비가 절반이 되어 이후
                    layer의 계산량이 줄어든다. 최댓값이 블록 안에서 이동하면 출력이 변하지 않으므로, 작은 평행이동에 대한 출력의 sensitivity도
                    낮아진다.
                </p>
                <p>
                    Stride가 2인 pooling은 2의 배수만큼의 평행이동에 대해서만 equivariant하다. 신호 <M x="(0, 1, 1, 0, 0, 0)"/>을 보자. 블록{" "}
                    <M x="(0,1), (1,0), (0,0)"/>의 최댓값은 <M x="(1, 1, 0)"/>이다. 한 칸 평행이동한 <M x="(0, 0, 1, 1, 0, 0)"/>에서는{" "}
                    <M x="(0, 1, 0)"/>이 나오며, 이는 처음 출력을 평행이동한 것이 아니다. Zhang(2019)은 이 현상을 subsampling에 의한 aliasing으로
                    분석했다.
                </p>
                <p>
                    어떤 unit의 값이 의존하는 입력 픽셀의 집합을 receptive field라고 한다. <M x="J_{l-1}"/>을 <M x="l-1"/>번째 layer에서 인접한
                    두 unit의 간격(입력 픽셀 단위)이라 하자. <M x="l"/>번째 layer의 unit은 인접한 unit <M x="k_l"/>개를 읽는다. 그중 첫 unit과
                    마지막 unit은 <M x="(k_l - 1) J_{l-1}"/> 픽셀 떨어져 있고, 각각 <M x="R_{l-1}"/> 픽셀에 의존한다. 따라서 합집합의 폭은{" "}
                    <M x="R_{l-1}"/>보다 이 거리만큼 넓다.
                </p>
            </>}/>
            <Equation x="R_l = R_{l-1} + (k_l - 1)\, J_{l-1}, \qquad J_l = J_{l-1}\, s_l, \qquad R_0 = J_0 = 1" terms={[
                ["R_l", t("width of the receptive field after layer l, in input pixels", "l번째 layer 이후 receptive field의 폭(입력 픽셀 단위)")],
                ["J_l", t("spacing between adjacent units of layer l, in input pixels", "l번째 layer에서 인접한 두 unit의 간격(입력 픽셀 단위)")],
                ["k_l", t("kernel or block size of layer l", "l번째 layer의 kernel 또는 블록 크기")],
                ["s_l", t("stride of layer l", "l번째 layer의 stride")],
            ]}/>
            <T en={<p>
                The second equation holds because moving by one unit in layer <M x="l"/> moves the kernel by <M x="s_l"/> units of layer{" "}
                <M x="l-1"/>. For unit strides, <M x="R"/> grows linearly with depth: three layers with 3×3 kernels give a width of 7, the same as one 7×7 kernel, with{" "}
                <M x="3 \times 9 C^2 = 27C^2"/> instead of <M x="49 C^2"/> weights for <M x="C"/> input and output maps (Simonyan &amp; Zisserman,
                2014). Strides multiply the growth of all later layers. The recurrence gives the largest region that can influence a unit. Luo
                et al. (2016) show that the influence is distributed unevenly within it and is concentrated around its center. The page{" "}
                <PageLink slug="cnn-architectures"/> derives its variance and compares the cost of different layers.
            </p>} ko={<p>
                두 번째 식은 <M x="l"/>번째 layer에서 unit 하나만큼 이동하면 kernel이 <M x="l-1"/>번째 layer에서 <M x="s_l"/>개 unit만큼
                이동하기 때문에 성립한다. Stride가 1이면 <M x="R"/>은 layer 수에 대해 선형으로 증가한다. 3×3 kernel을 쓰는 layer 세 개의 폭은
                7이며 이는 7×7 kernel 하나와 같다. 입력과 출력의 map이 <M x="C"/>개일 때 weight의 수는 <M x="49 C^2"/>이 아니라{" "}
                <M x="3 \times 9 C^2 = 27C^2"/>이다(Simonyan &amp; Zisserman, 2014). Stride는 이후 모든 layer에서 폭의 증가량에 곱해진다. 이
                점화식은 unit에 영향을 줄 수 있는 최대 영역을 나타낸다. Luo et al.(2016)은 그 영역 안에서 영향이 고르지 않으며 중심 부근에 집중됨을
                보였다. <PageLink slug="cnn-architectures"/> 페이지에서 그 분산을 유도하고 여러 layer의 비용을 비교한다.
            </p>}/>

            <h2>{t("Gradient of a Convolutional Layer", "Convolutional layer의 gradient")}</h2>
            <T en={<p>
                Let <M x="\delta_{o,r,c} = \partial L / \partial z_{o,r,c}"/> be given by the following layer. The weight{" "}
                <M x="w_{o,i,u,v}"/> occurs in the equation of <M x="z_{o,r,c}"/> for every position <M x="(r, c)"/>, with the
                factor <M x="x_{i,r+u,c+v}"/>. The chain rule sums over these occurrences. For the input, the value{" "}
                <M x="x_{i,r,c}"/> occurs in <M x="z_{o,r',c'}"/> exactly when <M x="r' + u = r"/> and <M x="c' + v = c"/>, that is, for{" "}
                <M x="r' = r - u"/> and <M x="c' = c - v"/>:
            </p>} ko={<p>
                <M x="\delta_{o,r,c} = \partial L / \partial z_{o,r,c}"/>가 다음 layer에서 주어졌다고 하자. Weight{" "}
                <M x="w_{o,i,u,v}"/>는 모든 위치 <M x="(r, c)"/>의 <M x="z_{o,r,c}"/> 식에 <M x="x_{i,r+u,c+v}"/>와 곱해져 나타난다. Chain
                rule은 이 모든 항을 더한다. 입력 값 <M x="x_{i,r,c}"/>는 <M x="r' + u = r"/>이고 <M x="c' + v = c"/>일 때, 즉{" "}
                <M x="r' = r - u"/>이고 <M x="c' = c - v"/>일 때 <M x="z_{o,r',c'}"/>의 식에 나타난다.
            </p>}/>
            <Equation x="\begin{gathered} \frac{\partial L}{\partial w_{o,i,u,v}} = \sum_{r,c} \delta_{o,r,c}\, x_{i,\,r+u,\,c+v}, \qquad \frac{\partial L}{\partial b_o} = \sum_{r,c} \delta_{o,r,c} \\ \frac{\partial L}{\partial x_{i,r,c}} = \sum_{o} \sum_{u,v} w_{o,i,u,v}\, \delta_{o,\,r-u,\,c-v} \end{gathered}" terms={[
                ["\\delta_{o,r,c}", t("derivative of the loss with respect to the output of kernel o at (r, c)", "o번 kernel의 (r, c) 출력에 대한 loss의 미분")],
                ["w_{o,i,u,v}", t("weight of kernel o for input map i at offset (u, v)", "o번 kernel이 i번 입력 map의 offset (u, v)에 적용하는 weight")],
                ["b_o", t("bias of kernel o", "o번 kernel의 bias")],
                ["x_{i,r,c}", t("input map i at row r, column c", "i번 입력 map의 r행 c열 값")],
                ["L", t("loss", "loss")],
            ]}/>
            <T en={<p>
                The gradient of the kernel is the cross-correlation of <M x="\delta"/> with the input, and the gradient of the input is a true
                convolution of <M x="\delta"/> with the kernel. The implementation computes the latter with the forward routine by reflecting the
                kernel and exchanging its input and output maps. Max pooling is locally the identity on the maximal element and constant in the
                others, so it passes the gradient only to the maximal element of each block. If several elements are equal and maximal, the implementation divides the
                gradient among them. This occurs often after the ReLU, where a whole block can be 0. In that case the ReLU sets the gradient of these
                units to 0.
            </p>} ko={<p>
                Kernel의 gradient는 <M x="\delta"/>와 입력의 cross-correlation이고, 입력의 gradient는 <M x="\delta"/>와 kernel의
                convolution이다. 구현에서는 kernel을 뒤집고 입력 map과 출력 map의 순서를 맞바꾼 뒤 forward 계산 함수로 입력의 gradient를 구한다. Max pooling은
                국소적으로 최대 원소에 대해서는 항등 함수이고 나머지 원소에 대해서는 상수이다. 따라서 각 블록의 최대 원소에만 gradient를 전파한다.
                최대인 원소가 여러 개이면 구현에서는 gradient를 똑같이 나눈다. ReLU 뒤에서는 블록 전체가 0인 경우가 많아 이런 상황이 자주 생기지만, 이
                경우 해당 unit의 gradient는 ReLU에서 0이 된다.
            </p>}/>

            <h2>{t("One Training Step by Hand", "학습 한 step의 계산 예")}</h2>
            <Example title={t("a 2×2 kernel, ReLU and a linear classifier", "2×2 kernel, ReLU, linear classifier")}>
                <T en={<p>
                    The network has a 3×3 input, one 2×2 kernel without padding, the ReLU, and a fully connected layer with two classes. The offsets are{" "}
                    <M x="u, v \in \{0, 1\}"/>, all biases are 0, and the label is class 2.
                </p>} ko={<p>
                    3×3 입력, padding이 없는 2×2 kernel 하나, ReLU, class가 두 개인 fully connected layer로 이루어진 신경망이다. Offset은{" "}
                    <M x="u, v \in \{0, 1\}"/>이고, bias는 모두 0이며, label은 class 2이다.
                </p>}/>
                <Equation x="x = \begin{pmatrix} 1 & 0 & 2 \\ 0 & 2 & 1 \\ 1 & 1 & 0 \end{pmatrix}, \qquad w = \begin{pmatrix} 1 & -1 \\ 0 & 1 \end{pmatrix}, \qquad V = \begin{pmatrix} 0.5 & -1 & 0 & -0.5 \\ 0 & 1 & 1 & 0 \end{pmatrix}" terms={[
                    ["x", t("input", "입력")],
                    ["w", t("kernel. Row u, column v contains the weight at offset (u, v)", "kernel. u행 v열이 offset (u, v)의 weight이다")],
                    ["V", t("weights of the fully connected layer, one row per class. The four columns correspond to the outputs of the convolution, read row by row", "fully connected layer의 weight. class마다 한 행이며, 네 열은 convolution의 출력을 행 순서로 읽은 것에 대응한다")],
                ]}/>
                <T en={<ol>
                    <li><strong>Convolution.</strong> The output size is <M x="3 - 2 + 1 = 2"/>. The four sums are{" "}
                        <M x="z_{11} = 1 \cdot 1 - 1 \cdot 0 + 0 \cdot 0 + 1 \cdot 2 = 3"/>,{" "}
                        <M x="z_{12} = 0 - 2 + 0 + 1 = -1"/>, <M x="z_{21} = 0 - 2 + 0 + 1 = -1"/> and{" "}
                        <M x="z_{22} = 2 - 1 + 0 + 0 = 1"/>.</li>
                    <li><strong>ReLU.</strong> The activations are <M x="a = (3, 0, 0, 1)"/>.</li>
                    <li><strong>Scores and loss.</strong> The scores are <M x="s = Va = (1.5 - 0.5,\; 0) = (1, 0)"/>. The softmax gives{" "}
                        <M x="p = (0.7311, 0.2689)"/>, and <M x="L = -\log 0.2689 = 1.3133"/>.</li>
                    <li><strong>Backward, classifier.</strong> <M x="\partial L / \partial s = p - (0, 1) = (0.7311, -0.7311)"/>. The gradient of{" "}
                        <M x="V"/> is the outer product with <M x="a"/>, with rows <M x="(2.1932, 0, 0, 0.7311)"/> and{" "}
                        <M x="(-2.1932, 0, 0, -0.7311)"/>. The gradient of <M x="a"/>,{" "}
                        <M x="V^{\top}(0.7311, -0.7311)"/>, has the components 0.3655, −1.4621, −0.7311 and −0.3655.</li>
                    <li><strong>Backward, ReLU.</strong> The second and third units have negative sums, so{" "}
                        <M x="\delta = (0.3655, 0, 0, -0.3655)"/>.</li>
                    <li><strong>Backward, kernel.</strong> The kernel gradient is the sum of the input patches weighted by{" "}
                        <M x="\delta"/>:</li>
                </ol>} ko={<ol>
                    <li><strong>Convolution.</strong> 출력 크기는 <M x="3 - 2 + 1 = 2"/>이다. 네 개의 합은{" "}
                        <M x="z_{11} = 1 \cdot 1 - 1 \cdot 0 + 0 \cdot 0 + 1 \cdot 2 = 3"/>,{" "}
                        <M x="z_{12} = 0 - 2 + 0 + 1 = -1"/>, <M x="z_{21} = 0 - 2 + 0 + 1 = -1"/>,{" "}
                        <M x="z_{22} = 2 - 1 + 0 + 0 = 1"/>이다.</li>
                    <li><strong>ReLU.</strong> Activation은 <M x="a = (3, 0, 0, 1)"/>이다.</li>
                    <li><strong>Score와 loss.</strong> Score는 <M x="s = Va = (1.5 - 0.5,\; 0) = (1, 0)"/>이다. Softmax의 결과는{" "}
                        <M x="p = (0.7311, 0.2689)"/>이고 <M x="L = -\log 0.2689 = 1.3133"/>이다.</li>
                    <li><strong>Backward, classifier.</strong> <M x="\partial L / \partial s = p - (0, 1) = (0.7311, -0.7311)"/>이다.{" "}
                        <M x="V"/>의 gradient는 <M x="a"/>와의 outer product이며, 두 행은 <M x="(2.1932, 0, 0, 0.7311)"/>과{" "}
                        <M x="(-2.1932, 0, 0, -0.7311)"/>이다. <M x="a"/>의 gradient는{" "}
                        <M x="V^{\top}(0.7311, -0.7311)"/>이고, 성분은 차례로 0.3655, −1.4621, −0.7311, −0.3655이다.</li>
                    <li><strong>Backward, ReLU.</strong> 둘째와 셋째 unit의 가중합이 음수이므로 <M x="\delta = (0.3655, 0, 0, -0.3655)"/>이다.</li>
                    <li><strong>Backward, kernel.</strong> Kernel의 gradient는 입력 patch를 <M x="\delta"/>로 가중하여 더한 값이다.</li>
                </ol>}/>
                <Equation x="\frac{\partial L}{\partial w} = 0.3655 \begin{pmatrix} 1 & 0 \\ 0 & 2 \end{pmatrix} - 0.3655 \begin{pmatrix} 2 & 1 \\ 1 & 0 \end{pmatrix} = \begin{pmatrix} -0.3655 & -0.3655 \\ -0.3655 & 0.7311 \end{pmatrix}" terms={[
                    ["\\partial L / \\partial w", t("gradient of the loss with respect to the kernel. The two matrices are the input patches at positions (1, 1) and (2, 2)", "kernel에 대한 loss의 gradient. 두 행렬은 위치 (1, 1)과 (2, 2)의 입력 patch이다")],
                ]}/>
                <T en={<p>
                    The gradient of the kernel bias is <M x="0.3655 - 0.3655 = 0"/>, and that of the classifier biases is{" "}
                    <M x="(0.7311, -0.7311)"/>. A step with <M x="\eta = 0.1"/> on all parameters gives the kernel{" "}
                    <M x="\begin{pmatrix} 1.0366 & -0.9634 \\ 0.0366 & 0.9269 \end{pmatrix}"/>. Recomputing the forward pass gives the scores{" "}
                    <M x="(0.0813, 0.7908)"/>, a probability of 0.6703 for the correct class, and a loss of 0.4000. The first-order model predicts a decrease of{" "}
                    <M x="\eta \lVert g \rVert^2 = 1.269"/>, whereas the actual decrease is 0.913. The difference is the effect of the curvature.
                </p>} ko={<p>
                    Kernel bias의 gradient는 <M x="0.3655 - 0.3655 = 0"/>이고, classifier bias의 gradient는 <M x="(0.7311, -0.7311)"/>이다. 모든
                    파라미터에 <M x="\eta = 0.1"/>인 step을 적용하면 kernel은{" "}
                    <M x="\begin{pmatrix} 1.0366 & -0.9634 \\ 0.0366 & 0.9269 \end{pmatrix}"/>가 된다. Forward pass를 다시 계산하면 score는{" "}
                    <M x="(0.0813, 0.7908)"/>, 정답 class의 확률은 0.6703, loss는 0.4000이다. 일차 근사가 예측하는 감소량은{" "}
                    <M x="\eta \lVert g \rVert^2 = 1.269"/>이지만 실제 감소량은 0.913이다. 이 차이는 loss의 곡률 때문에 생긴다.
                </p>}/>
            </Example>

            <h2>{t("The Trained Network", "학습한 신경망")}</h2>
            <T en={<p>
                Table 1 applies the formulas above to the network on this page. The number of multiplications of a convolutional layer
                is the number of its outputs times <M x="Ck^2"/>, because every output is a sum of that many products.
            </p>} ko={<p>
                표 1은 위의 식을 이 페이지의 신경망에 적용한 결과이다. 출력 하나가 <M x="Ck^2"/>개의 곱을 더한 값이므로, convolutional layer의
                곱셈 횟수는 출력의 수에 <M x="Ck^2"/>을 곱한 값이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Layers of the network", "표 1. 신경망의 layer 구성")}</caption>
                <thead><tr>
                    <th>layer</th><th>{t("output", "출력")}</th><th>{t("parameters", "파라미터")}</th><th>{t("multiplications", "곱셈 횟수")}</th><th><M x="R_l"/></th><th><M x="J_l"/></th>
                </tr></thead>
                <tbody>
                    <tr><th>convolution 3×3, ReLU</th><td>8×28×28</td><td>80</td><td>56,448</td><td>3</td><td>1</td></tr>
                    <tr><th>max pooling 2×2</th><td>8×14×14</td><td>0</td><td>0</td><td>4</td><td>2</td></tr>
                    <tr><th>convolution 3×3, ReLU</th><td>16×14×14</td><td>1,168</td><td>225,792</td><td>8</td><td>2</td></tr>
                    <tr><th>max pooling 2×2</th><td>16×7×7</td><td>0</td><td>0</td><td>10</td><td>4</td></tr>
                    <tr><th>fully connected</th><td>10</td><td>7,850</td><td>7,840</td><td>28</td><td></td></tr>
                </tbody>
            </table>
            <T en={<p>
                The convolutional layers contain 14% of the 9,098 parameters and perform 97% of the 290,080 multiplications. Parameter sharing
                reduces storage and the number of quantities to be estimated, but every shared weight is still applied at every position.
                The fully connected layer uses separate weights for each position and combines all 784 activations, so the property of translation equivariance ends
                there. The training procedure uses Adam for 4 epochs with batches of 64 images. The learning rate decreases linearly from{" "}
                <M x="2 \times 10^{-3}"/> to 0. Each batch is translated by up to two pixels in each direction.
            </p>} ko={<p>
                Convolutional layer는 파라미터 9,098개의 14%를 차지하고, 곱셈 290,080회의 97%를 수행한다. Parameter sharing은 저장해야 할 값과
                추정해야 할 값의 수를 줄이지만, 공유한 weight도 모든 위치에 적용해야 한다. Fully connected layer는 위치마다 다른 weight를
                사용하여 activation 784개를 모두 결합하므로, translation equivariance는 이 layer에서 성립하지 않는다. 학습에는
                Adam을 사용했으며, 4 epoch 동안 batch size 64로 학습했다. Learning rate는 <M x="2 \times 10^{-3}"/>에서 0까지 선형으로 감소시켰다.
                각 batch는 가로와 세로로 최대 두 픽셀 평행이동했다.
            </p>}/>

            <Algorithm code={`def cnn(x):
    for layer in 1, 2:
        a ← conv(x, W, b) with zero padding       # 1
        a ← max(0, a)                             # 2
        x ← maximum of each 2 × 2 block of a      # 3
    z ← W_fcᵀ flatten(x) + b_fc                   # 4
    return softmax(z)

def train(images, labels):
    θ ← random kernels and weights, zero biases   # 5
    repeat:
        draw a batch and translate it
        p ← cnn(batch), keeping every activation  # 6
        δ ← (p − one_hot(labels)) / batch size    # 7
        g ← derivatives of all θ, last layer first  # 8
        θ ← optimizer step with g                 # 9`} steps={[
                {
                    en: "The same 3 × 3 kernels are applied at every position. Zero padding keeps the height and width.",
                    ko: "모든 위치에 같은 3 × 3 kernel을 적용한다. Zero padding을 쓰므로 높이와 너비가 유지된다.",
                },
                {
                    en: "ReLU is applied to every element.",
                    ko: "ReLU를 원소마다 적용한다.",
                },
                {
                    en: "Max pooling halves the height and the width.",
                    ko: "Max pooling으로 높이와 너비가 절반이 된다.",
                },
                {
                    en: "The fully connected layer computes one logit per class from all remaining activations.",
                    ko: "Fully connected layer는 남은 activation 전체에서 class마다 logit 하나를 계산한다.",
                },
                {
                    en: "Equal initial weights would give the units of a layer equal gradients, and the units would remain identical. Random values prevent this.",
                    ko: "Weight의 초깃값이 모두 같으면 한 layer의 unit들이 같은 gradient를 받아 계속 같은 값을 갖는다. 이를 막기 위해 무작위 값을 사용한다.",
                },
                {
                    en: "The backward pass needs the input of every layer, the sign of the sums before the ReLU and the position of each maximum.",
                    ko: "Backward pass에는 모든 layer의 입력, ReLU 이전 가중합의 부호, 각 최댓값의 위치가 필요하다.",
                },
                {
                    en: "This is the derivative of the mean cross-entropy with respect to the scores.",
                    ko: "평균 cross-entropy를 score로 미분한 값이다.",
                },
                {
                    en: "Backpropagation. The tests of the repository compare these derivatives with finite differences.",
                    ko: "Backpropagation이다. 저장소의 테스트는 이 미분을 finite difference와 비교한다.",
                },
                {
                    en: "The number of steps is fixed in advance. No parameter depends on the test images.",
                    ko: "Step 수는 미리 정한다. 테스트 이미지는 파라미터를 정하는 데 사용하지 않는다.",
                },
            ]}/>

            <h2>{t("Training Procedure", "학습 방법")}</h2>
            <T en={<ul>
                <li><strong>Optimizer.</strong> The parameters are updated by Adam with its default constants <M x="\beta_1 = 0.9"/>, <M x="\beta_2 = 0.999"/> and <M x="\epsilon = 10^{-8}"/>. Adam divides the averaged gradient of each parameter by an
                    estimate of its magnitude. The page <PageLink slug="optimization"/> derives the method and the condition on the learning rate of gradient descent.</li>
                <li><strong>Initial weights.</strong> The weights of both convolutional layers start with the variance <M x="2/n"/> (He et al., 2015), where <M x="n = Ck^2"/> is the number of inputs of a unit, here 9 and 72. This choice keeps the scale of the weighted sums
                    constant over ReLU layers. Deeper networks additionally use batch normalization and residual connections. With only two convolutional layers they are not needed here. The page <PageLink slug="normalization"/> derives all three.</li>
                <li><strong>Regularization.</strong> The translation of the training images is a form of data augmentation. It states explicitly that the class does not depend on small shifts. The network attains 98.15% on the 60,000 training images and 98.42% on the 10,000 test
                    images, both without translation, so there is no indication of overfitting. Larger networks need further methods, which the page <PageLink slug="generalization"/> treats.</li>
            </ul>} ko={<ul>
                <li><strong>Optimizer.</strong> 파라미터는 Adam으로 갱신하며 기본 상수 <M x="\beta_1 = 0.9"/>, <M x="\beta_2 = 0.999"/>, <M x="\epsilon = 10^{-8}"/>을 사용한다. Adam은 파라미터마다 gradient의 평균을 gradient 크기의 추정값으로
                    나눈다. 이 방법의 유도와 gradient descent의 learning rate에 대한 조건은 <PageLink slug="optimization"/> 페이지에서 다룬다.</li>
                <li><strong>Weight의 초깃값.</strong> 두 convolutional layer의 weight는 분산이 <M x="2/n"/>인 분포에서 추출한다(He et al., 2015). <M x="n = Ck^2"/>은 unit의 입력 수이며 각각 9와 72이다. 이렇게 정하면 ReLU layer를 지나도 가중합의 크기가
                    유지된다. 더 깊은 신경망에서는 batch normalization과 residual connection도 사용하지만, 이 신경망은 convolutional layer가 두 개뿐이므로 필요하지 않다. 세 방법은 <PageLink slug="normalization"/> 페이지에서 유도한다.</li>
                <li><strong>Regularization.</strong> 학습 이미지의 평행이동은 data augmentation에 해당하며, class가 작은 이동에 의존하지 않는다는 정보를 데이터로 제공한다. 평행이동을 적용하지 않은 학습 이미지 60,000장에서의 정확도는 98.15%, 테스트 이미지 10,000장에서의 정확도는 98.42%이므로
                    overfitting의 징후는 없다. 더 큰 신경망에 필요한 방법은 <PageLink slug="generalization"/> 페이지에서 다룬다.</li>
            </ul>}/>

            <h2>Demo</h2>
            <T en={<p>
                Figure 1 shows the activations of the trained network for the given input. Selecting a unit marks the region of the preceding
                layer on which it depends. For a convolutional unit, the numerical evaluation of the sum in the section on convolution is also displayed. A drawn digit
                is rescaled and centered by its center of mass, following the preprocessing of MNIST.
            </p>} ko={<p>
                그림 1은 주어진 입력에 대한 신경망의 activation이다. Unit을 선택하면 그 unit이 의존하는 이전 layer의 영역이 표시된다.
                Convolutional layer의 unit이면 convolution 절의 합을 실제 수치로 계산한 과정도 함께 표시된다. 직접 그린 숫자는 MNIST의 전처리 방식에
                따라 크기를 조정하고 무게중심을 중앙에 맞춘 뒤 입력한다.
            </p>}/>
            <CnnLab/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<p>
                Translation equivariance of the feature maps does not make the classifier invariant to translation. Table 2 reports the test
                accuracy when each image is translated by a fixed number of pixels without rescaling or centering.
            </p>} ko={<p>
                Feature map이 translation equivariant하더라도 classifier의 출력이 평행이동에 대해 불변인 것은 아니다. 표 2는 크기 조정이나 중심 맞춤
                없이 이미지를 정해진 픽셀 수만큼 평행이동했을 때의 테스트 정확도이다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Accuracy on the 10,000 test images after translation, averaged over the directions up, down, left and right", "표 2. 테스트 이미지 10,000장을 평행이동한 뒤의 정확도. 상하좌우 네 방향의 평균")}</caption>
                <thead><tr><th>{t("translation (pixels)", "평행이동(픽셀)")}</th>{[0, 1, 2, 3, 4, 5, 6].map((n) => <th key={n}>{n}</th>)}</tr></thead>
                <tbody>
                    <tr><th>{t("accuracy (%)", "정확도(%)")}</th><td>98.42</td><td>98.25</td><td>97.39</td><td>94.53</td><td>84.94</td><td>64.27</td><td>41.91</td></tr>
                </tbody>
            </table>
            <T en={<>
                <p>
                    The accuracy decreases little within the two pixels used for data augmentation and strongly beyond them, since the fully connected layer
                    has separate weights for each position. Averaging each feature map over all positions before the classifier (global average pooling) removes this
                    dependence on position, apart from the effects of the border and of subsampling. More generally, accuracy on MNIST does not transfer to inputs from a different distribution, such as digits with
                    a frame or a textured background.
                </p>
                <p>
                    The linear classifier also fixes the size of the input, and the architecture has no representation of temporal order. It is
                    therefore not directly applicable to sequences of variable length. Recurrent networks (<PageLink slug="rnn"/>)
                    address this limitation.
                </p>
            </>} ko={<>
                <p>
                    정확도는 data augmentation에 사용한 두 픽셀 이내에서는 조금만 감소하고, 그보다 크게 이동하면 크게 감소한다. Fully connected layer가
                    위치마다 다른 weight를 사용하기 때문이다. Classifier 앞에서 각 feature map을 모든 위치에 대해 평균하면(global average pooling), 경계와 subsampling의 영향을
                    제외하고 위치에 대한 의존이 없어진다. 일반적으로 MNIST에서 측정한 정확도는 테두리나 무늬 배경이 있는 숫자처럼 분포가 다른 입력에서는
                    유지되지 않는다.
                </p>
                <p>
                    또한 linear classifier 때문에 입력의 크기가 고정되며, 구조상 시간적 순서를 표현하지 않는다. 따라서 길이가 가변적인 sequence에는
                    직접 적용할 수 없다. 이 한계를 다루는 recurrent neural network는 <PageLink slug="rnn"/> 페이지에서 설명한다.
                </p>
            </>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/vision/cnn.py", code: python}, {path: "document/src/engine/cnn.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>Y. LeCun, L. Bottou, Y. Bengio, P. Haffner, <a href="https://doi.org/10.1109/5.726791">Gradient-based learning applied to document recognition</a>, Proceedings of the IEEE, 1998.</li>
                <li>A. Krizhevsky, I. Sutskever, G. E. Hinton, <a href="https://doi.org/10.1145/3065386">ImageNet classification with deep convolutional neural networks</a>, Communications of the ACM, 2017 (NeurIPS 2012).</li>
                <li>M. D. Zeiler, R. Fergus, <a href="https://arxiv.org/abs/1311.2901">Visualizing and Understanding Convolutional Networks</a>, 2013.</li>
                <li>K. Simonyan, A. Zisserman, <a href="https://arxiv.org/abs/1409.1556">Very Deep Convolutional Networks for Large-Scale Image Recognition</a>, 2014.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1502.01852">Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification</a>, 2015.</li>
                <li>V. Dumoulin, F. Visin, <a href="https://arxiv.org/abs/1603.07285">A guide to convolution arithmetic for deep learning</a>, 2016.</li>
                <li>W. Luo, Y. Li, R. Urtasun, R. Zemel, <a href="https://arxiv.org/abs/1701.04128">Understanding the Effective Receptive Field in Deep Convolutional Neural Networks</a>, NeurIPS 2016.</li>
                <li>R. Zhang, <a href="https://arxiv.org/abs/1904.11486">Making Convolutional Networks Shift-Invariant Again</a>, 2019.</li>
            </ul>
        </>
    )
}

export default Cnn
