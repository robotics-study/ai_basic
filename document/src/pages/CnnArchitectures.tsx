import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import ArchitectureLab from "../views/ArchitectureLab"
import python from "../../../python/ai/vision/architectures.py?raw"
import typescript from "../engine/architectures.ts?raw"

const CnnArchitectures = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A convolutional network is a sequence of layers, and its designer chooses the kernel sizes, the numbers of maps, the strides and the connections between the layers. This page derives what these choices determine: the region of the image that a unit can use,
                and the number of parameters and multiplications. The results explain the structure of the published networks VGG, ResNet, MobileNet, EfficientNet and ConvNeXt. The last part treats the reuse of a trained network for a new task with few labeled images.
            </p>} ko={<p>
                Convolutional network는 여러 layer를 이은 것이며, 설계할 때 kernel 크기, map의 수, stride, layer 사이의 연결을 정한다. 이 페이지에서는 이러한 선택에 따라 정해지는 두 가지, 즉 unit이 사용할 수 있는 이미지 영역과 파라미터 및 곱셈의 수를
                유도한다. 이 결과로 VGG, ResNet, MobileNet, EfficientNet, ConvNeXt의 구조를 설명한다. 마지막 부분에서는 label이 있는 이미지가 적은 새로운 task에 학습된 신경망을 다시 사용하는 방법을 다룬다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given are an image size, a number of classes and a budget for parameters and multiplications. Sought is a composition of layers whose accuracy on new images is as high as possible within the budget. Accuracy cannot be computed from the architecture alone, and it is measured after training. The
                cost and the receptive field follow from the shapes. For one convolutional layer whose maps are divided into <M x="g"/> groups they are
            </p>} ko={<p>
                이미지의 크기, class의 수, 그리고 파라미터와 곱셈의 수에 대한 제한이 주어진다. 구하려는 것은 이 제한 안에서 새로운 이미지에 대한 정확도가 가장 높은 layer의 구성이다. 정확도는 구조만으로 계산할 수 없으므로 학습한 뒤에 측정한다. 비용과 receptive field는
                layer의 크기에서 바로 계산된다. Map을 <M x="g"/>개의 group으로 나눈 convolutional layer 하나의 비용은 다음과 같다.
            </p>}/>
            <Equation x="P = C' \left( \frac{C}{g}\, k^2 + 1 \right), \qquad M = H' W'\, C'\, \frac{C}{g}\, k^2" terms={[
                ["P", t("number of parameters, including one bias per output map", "파라미터의 수. 출력 map마다 bias 하나를 포함한다")],
                ["M", t("number of multiplications for one image", "이미지 한 장에 대한 곱셈 횟수")],
                ["C, C'", t("numbers of input and output maps", "입력 map과 출력 map의 수")],
                ["H', W'", t("height and width of the output maps", "출력 map의 높이와 너비")],
                ["k", t("kernel size", "kernel 크기")],
                ["g", t("new term: number of groups. The input and output maps are divided into g groups, and an output map reads only the input maps of its own group", "새로 추가된 항. group의 수. 입력 map과 출력 map을 g개의 group으로 나누고, 출력 map은 자기 group의 입력 map만 읽는다")],
            ]}/>
            <T en={<>
                <p>
                    For <M x="g = 1"/> this is the layer of the page <PageLink slug="cnn"/>. The papers cited here call <M x="M"/> the number of multiply-adds or FLOPs. Two special cases are used throughout:
                </p>
                <ul>
                    <li>A <strong>1×1 convolution</strong> (<M x="k = 1"/>) combines the maps at each position and reads no neighbors. It applies the same linear map to the vector of <M x="C"/> values at every position (Lin et al., 2013).</li>
                    <li>A <strong>depthwise convolution</strong> (<M x="g = C = C'"/>) filters each map with its own kernel and does not combine maps.</li>
                </ul>
            </>} ko={<>
                <p>
                    <M x="g = 1"/>이면 <PageLink slug="cnn"/> 페이지의 layer이다. 이 페이지에서 인용한 논문들은 <M x="M"/>을 multiply-adds 또는 FLOPs라고 부른다. 다음 두 가지 특수한 경우를 계속 사용한다.
                </p>
                <ul>
                    <li><strong>1×1 convolution</strong>(<M x="k = 1"/>)은 각 위치에서 map들을 결합하며 이웃 위치는 읽지 않는다. 모든 위치에서 <M x="C"/>개의 값으로 된 벡터에 같은 선형 변환을 적용하는 것과 같다(Lin et al., 2013).</li>
                    <li><strong>Depthwise convolution</strong>(<M x="g = C = C'"/>)은 map마다 별도의 kernel을 적용하며 map들을 결합하지 않는다.</li>
                </ul>
            </>}/>

            <h2>{t("Receptive Field of a Stack", "여러 layer의 receptive field")}</h2>
            <T en={<p>
                The page <PageLink slug="cnn"/> derives how one layer enlarges the receptive field. Solving that recurrence gives a closed form for a whole network. A dilation <M x="d"/> places the weights of a kernel <M x="d"/> positions apart, so the kernel covers <M x="d(k-1) + 1"/> positions.
            </p>} ko={<p>
                <PageLink slug="cnn"/> 페이지에서는 layer 하나가 receptive field를 얼마나 넓히는지 유도했다. 그 점화식을 풀면 신경망 전체에 대한 식을 얻는다. Dilation이 <M x="d"/>이면 kernel의 weight 사이의 간격이 <M x="d"/>이므로, kernel은{" "}
                <M x="d(k-1) + 1"/>개 위치의 범위를 읽는다.
            </p>}/>
            <Theorem title={t("receptive field of a stack", "여러 layer의 receptive field")}>
                <Equation x="R_L = 1 + \sum_{l=1}^{L} d_l\, (k_l - 1) \prod_{i=1}^{l-1} s_i" terms={[
                    ["R_L", t("width of the receptive field after L layers, in input pixels", "L개 layer 이후 receptive field의 폭(입력 픽셀 단위)")],
                    ["k_l, s_l", t("kernel size and stride of layer l", "l번째 layer의 kernel 크기와 stride")],
                    ["d_l", t("new term: dilation of layer l, 1 for an ordinary convolution", "새로 추가된 항. l번째 layer의 dilation. 일반적인 convolution에서는 1")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    By induction on <M x="L"/>. For <M x="L = 0"/> a unit is a pixel and <M x="R_0 = 1"/>. Adjacent units of layer <M x="L-1"/> are <M x="J_{L-1} = \prod_{i<L} s_i"/> pixels apart, because each stride multiplies the distance. A unit of layer <M x="L"/> reads{" "}
                    <M x="k_L"/> units whose first and last are <M x="d_L (k_L - 1)"/> units and hence <M x="d_L (k_L - 1) J_{L-1}"/> pixels apart. Each of them covers <M x="R_{L-1}"/> pixels, so the covered interval has the length{" "}
                    <M x="R_{L-1} + d_L (k_L - 1) J_{L-1}"/>. Inserting the formula for <M x="R_{L-1}"/> completes the step.
                </p>} ko={<p>
                    <M x="L"/>에 대한 귀납법을 쓴다. <M x="L = 0"/>이면 unit은 픽셀이고 <M x="R_0 = 1"/>이다. Stride마다 간격이 곱해지므로 <M x="L-1"/>번째 layer에서 인접한 unit의 간격은 <M x="J_{L-1} = \prod_{i<L} s_i"/> 픽셀이다. <M x="L"/>번째 layer의 unit은{" "}
                    <M x="k_L"/>개의 unit을 읽는다. 그중 처음과 마지막은 unit <M x="d_L (k_L - 1)"/>개, 즉 <M x="d_L (k_L - 1) J_{L-1}"/> 픽셀 떨어져 있다. 각 unit이 <M x="R_{L-1}"/> 픽셀을 읽으므로 전체 구간의 길이는{" "}
                    <M x="R_{L-1} + d_L (k_L - 1) J_{L-1}"/>이다. 여기에 <M x="R_{L-1}"/>의 식을 대입하면 증명이 끝난다.
                </p>}/>
            </Proof>
            <T en={<p>
                With unit strides, <M x="L"/> layers of 3×3 kernels cover <M x="2L + 1"/> pixels. Large kernels reach the same width with fewer layers, but at a higher cost.
            </p>} ko={<p>
                Stride가 모두 1이면 3×3 kernel을 쓰는 layer <M x="L"/>개의 폭은 <M x="2L + 1"/>이다. 큰 kernel을 쓰면 더 적은 layer로 같은 폭에 도달하지만 비용이 더 크다.
            </p>}/>
            <Theorem title={t("3×3 kernels need the fewest weights", "3×3 kernel의 weight가 가장 적다")}>
                <T en={<p>
                    Consider stacks of ordinary convolutions with <M x="C"/> maps throughout, stride 1 and odd kernel sizes <M x="k_l \ge 3"/>. Among those with the receptive field <M x="R"/>, the stack of <M x="(R-1)/2"/> layers with 3×3 kernels has the fewest weights,{" "}
                    <M x="\tfrac{9}{2}(R - 1)\, C^2"/>.
                </p>} ko={<p>
                    모든 layer의 map이 <M x="C"/>개이고 stride가 1이며 kernel 크기 <M x="k_l \ge 3"/>이 홀수인 일반적인 convolution을 여러 개 이은 구조를 생각하자. Receptive field가 <M x="R"/>인 구조 가운데 weight의 수가 가장 적은 것은 3×3 kernel을 쓰는 layer{" "}
                    <M x="(R-1)/2"/>개이며, 그 수는 <M x="\tfrac{9}{2}(R - 1)\, C^2"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The number of weights is <M x="C^2 \sum_l k_l^2 = C^2 \sum_l (k_l - 1) f(k_l)"/> with <M x="f(k) = k^2/(k - 1)"/>. Writing <M x="f(k) = (k - 1) + 2 + 1/(k - 1)"/> shows that <M x="f'(k) = 1 - 1/(k-1)^2 \ge 0"/> for <M x="k \ge 2"/>, so{" "}
                    <M x="f(k_l) \ge f(3) = \tfrac92"/>. By the previous theorem <M x="\sum_l (k_l - 1) = R - 1"/>, which gives the bound. It is attained if every <M x="k_l = 3"/>.
                </p>} ko={<p>
                    Weight의 수는 <M x="C^2 \sum_l k_l^2 = C^2 \sum_l (k_l - 1) f(k_l)"/>이고 <M x="f(k) = k^2/(k - 1)"/>이다. <M x="f(k) = (k - 1) + 2 + 1/(k - 1)"/>이므로 <M x="k \ge 2"/>에서 <M x="f'(k) = 1 - 1/(k-1)^2 \ge 0"/>이고, 따라서{" "}
                    <M x="f(k_l) \ge f(3) = \tfrac92"/>이다. 앞의 정리에 의해 <M x="\sum_l (k_l - 1) = R - 1"/>이므로 하한을 얻는다. 모든 <M x="k_l = 3"/>이면 등호가 성립한다.
                </p>}/>
            </Proof>
            <T en={<p>
                The cost per pixel of width, <M x="f(k)"/>, is 4.5 for <M x="k = 3"/>, 6.25 for 5, 8.17 for 7 and 12.1 for 11. The stack also contains more activation functions. This is the argument of Simonyan and Zisserman (2014) for VGG. It holds for ordinary convolutions only. In a depthwise layer the kernels
                have <M x="C k^2"/> weights in total, which is small compared with the <M x="C^2"/> weights of a 1×1 layer, and kernels of 7×7 cost little.
            </p>} ko={<p>
                폭을 한 픽셀 늘리는 비용 <M x="f(k)"/>는 <M x="k = 3"/>에서 4.5, 5에서 6.25, 7에서 8.17, 11에서 12.1이다. Layer가 많으면 activation function도 더 많이 들어간다. 이것이 Simonyan과 Zisserman(2014)이 VGG에서 제시한 근거이다. 이 논거는 일반적인 convolution에만
                적용된다. Depthwise layer의 weight는 모두 <M x="C k^2"/>개이며 1×1 layer의 <M x="C^2"/>개에 비해 적으므로, 7×7 kernel을 써도 비용이 거의 늘지 않는다.
            </p>}/>

            <h2>{t("Influence Within the Receptive Field", "Receptive field 안에서의 영향")}</h2>
            <T en={<p>
                The receptive field contains all pixels that can influence a unit. Their influence differs. A pixel at the border of the field is connected to the unit by a single path through the layers, and a pixel in the center by many. Luo et al. (2016) measure the influence by the derivative of the unit with respect to the pixel
                and call the region with a non-negligible value the effective receptive field.
            </p>} ko={<p>
                Receptive field는 unit에 영향을 줄 수 있는 모든 픽셀을 포함하지만, 영향의 크기는 픽셀마다 다르다. 가장자리의 픽셀은 layer들을 지나는 경로 하나로만 unit과 연결되고, 중심의 픽셀은 많은 경로로 연결된다. Luo et al.(2016)은 unit을 픽셀로 미분한 값으로 영향을 측정하고, 무시할 수 없는
                값을 갖는 영역을 effective receptive field라고 불렀다.
            </p>}/>
            <Theorem title={t("variance of the influence", "영향의 분산")}>
                <T en={<p>
                    Let the layers be linear with nonnegative kernels that sum to 1, and let <M x="v_l"/> be the variance of the kernel of layer <M x="l"/> along one axis, as a distribution over its positions <M x="1, \dots, k_l"/>. Then the derivatives of a unit by the pixels along this axis form a probability distribution with the variance
                </p>} ko={<p>
                    모든 layer가 선형이고 kernel의 성분은 음수가 아니며 합이 1이라 하자. <M x="v_l"/>은 <M x="l"/>번째 layer의 kernel을 위치 <M x="1, \dots, k_l"/>에 대한 분포로 보았을 때 한 축 방향의 분산이다. 그러면 unit을 이 축의 픽셀들로 미분한 값은 확률분포를 이루고, 분산은 다음과 같다.
                </p>}/>
                <Equation x="\sigma_L^2 = \sum_{l=1}^{L} J_{l-1}^2\, d_l^2\, v_l, \qquad J_{l-1} = \prod_{i=1}^{l-1} s_i, \qquad v_l = \frac{k_l^2 - 1}{12}" terms={[
                    ["\\sigma_L^2", t("new term: variance of the influence along one axis, in squared input pixels", "새로 추가된 항. 한 축 방향에서 영향의 분산(입력 픽셀의 제곱 단위)")],
                    ["J_{l-1}", t("distance between adjacent units of layer l − 1, in input pixels", "l − 1번째 layer에서 인접한 unit의 간격(입력 픽셀 단위)")],
                    ["v_l", t("new term: variance of the kernel of layer l. The given value holds for a uniform kernel", "새로 추가된 항. l번째 layer의 kernel의 분산. 적힌 값은 균일한 kernel에 대한 것이다")],
                    ["d_l, k_l, s_l", t("dilation, kernel size and stride of layer l", "l번째 layer의 dilation, kernel 크기, stride")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    By the chain rule, the derivative is the sum over all paths from the pixel to the unit of the products of the weights along the path. Let <M x="U_l"/> be independent random positions with the kernels as distributions. The product of the weights is the probability of the path{" "}
                    <M x="(U_1, \dots, U_L)"/>, and the path ends at the pixel with the offset <M x="\sum_l J_{l-1} d_l U_l"/>. The sum over all paths to one pixel is therefore the probability of this offset. The variance of a sum of independent variables is the sum of the variances. For a uniform distribution on{" "}
                    <M x="1, \dots, k"/> it is <M x="(k^2 - 1)/12"/>.
                </p>} ko={<p>
                    Chain rule에 의해 미분은 픽셀에서 unit으로 가는 모든 경로에 대해, 경로에 있는 weight의 곱을 더한 값이다. <M x="U_l"/>을 kernel을 분포로 갖는 서로 독립인 위치라 하자. Weight의 곱은 경로 <M x="(U_1, \dots, U_L)"/>의 확률이고, 이 경로는 offset이{" "}
                    <M x="\sum_l J_{l-1} d_l U_l"/>인 픽셀에서 끝난다. 따라서 한 픽셀로 가는 모든 경로의 합은 이 offset의 확률이다. 독립인 변수의 합의 분산은 분산의 합이고, <M x="1, \dots, k"/>의 균등분포의 분산은 <M x="(k^2 - 1)/12"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                For many layers of equal kind, the central limit theorem makes the distribution approximately Gaussian. The receptive field grows in proportion to <M x="L"/>, and <M x="\sigma_L"/> only in proportion to <M x="\sqrt{L}"/>. Strides and dilations act on both through the factors <M x="J_{l-1} d_l"/>. A residual
                block that averages its input and its layers, <M x="y = \tfrac12 (x + F(x))"/>, passes half of the influence without spreading it, and therefore contributes only half of the variance.
            </p>} ko={<p>
                같은 종류의 layer가 많으면 중심극한정리에 의해 분포가 Gaussian에 가까워진다. Receptive field는 <M x="L"/>에 비례하여 커지지만 <M x="\sigma_L"/>은 <M x="\sqrt{L}"/>에 비례한다. Stride와 dilation은 인자 <M x="J_{l-1} d_l"/>을 통해 두 값을 모두 키운다. 입력과 layer의 출력을 평균하는
                residual block <M x="y = \tfrac12 (x + F(x))"/>은 영향의 절반을 퍼뜨리지 않고 통과시키므로 분산에 절반만 기여한다.
            </p>}/>
            <Example title={t("twenty layers of 3×3 kernels", "3×3 kernel을 쓰는 layer 20개")}>
                <T en={<p>
                    The kernel variance is <M x="(9 - 1)/12 = \tfrac23"/>. After 20 layers <M x="R = 41"/> and <M x="\sigma = \sqrt{40/3} = 3.65"/>. An interval of <M x="\pm 2\sigma"/>, 14.6 pixels wide, holds 96% of the influence. After 40 layers <M x="R = 81"/>, and the interval has grown only to 20.7 pixels. If
                    each layer is a residual block, the interval after 20 layers is 10.3 pixels wide.
                </p>} ko={<p>
                    Kernel의 분산은 <M x="(9 - 1)/12 = \tfrac23"/>이다. Layer 20개를 지나면 <M x="R = 41"/>, <M x="\sigma = \sqrt{40/3} = 3.65"/>이고, 폭이 14.6 픽셀인 구간 <M x="\pm 2\sigma"/>에 영향의 96%가 들어 있다. Layer 40개에서는 <M x="R = 81"/>이지만 이 구간의 폭은 20.7 픽셀이다. 각 layer가
                    residual block이면 layer 20개 이후의 폭은 10.3 픽셀이다.
                </p>}/>
            </Example>
            <T en={<p>
                Trained kernels are neither uniform nor nonnegative, so the theorem describes the effect of the architecture and not a particular network. Luo et al. measured that random weights also give a Gaussian shape, that skip connections make the effective receptive field smaller, and that it grows during training.
            </p>} ko={<p>
                학습된 kernel은 균일하지 않고 음수도 포함하므로, 이 정리는 특정한 신경망이 아니라 구조의 효과를 나타낸다. Luo et al.은 무작위 weight에서도 Gaussian 모양이 나타나고, skip connection이 있으면 effective receptive field가 작아지며, 학습하는 동안 커진다는 것을 측정했다.
            </p>}/>

            <h2>{t("Factorized Convolutions", "Convolution의 분해")}</h2>
            <T en={<p>
                An ordinary convolution with <M x="C"/> input and output maps has <M x="k^2 C^2"/> weights. The factor <M x="C^2"/> connects all pairs of maps, and the factor <M x="k^2"/> connects neighboring positions. The following blocks separate the two tasks.
            </p>} ko={<p>
                입력과 출력의 map이 각각 <M x="C"/>개인 일반적인 convolution의 weight는 <M x="k^2 C^2"/>개이다. 인자 <M x="C^2"/>은 모든 map의 쌍을 연결하고 인자 <M x="k^2"/>은 이웃 위치를 연결한다. 다음 block들은 두 역할을 나눈다.
            </p>}/>
            <h3>Bottleneck</h3>
            <T en={<p>
                A bottleneck block (He et al., 2016a) reduces the number of maps by a factor <M x="r"/> with a 1×1 layer, applies the <M x="k \times k"/> kernels to the reduced maps, and restores the number with a second 1×1 layer:
            </p>} ko={<p>
                Bottleneck block(He et al., 2016a)은 1×1 layer로 map의 수를 <M x="r"/>분의 1로 줄이고, 줄인 map에 <M x="k \times k"/> kernel을 적용한 뒤, 두 번째 1×1 layer로 map의 수를 되돌린다.
            </p>}/>
            <Equation x="C \cdot \frac{C}{r} + k^2 \left( \frac{C}{r} \right)^{\!2} + \frac{C}{r} \cdot C = C^2 \left( \frac{2}{r} + \frac{k^2}{r^2} \right)" terms={[
                ["C", t("number of input and output maps of the block", "block의 입력 map과 출력 map의 수")],
                ["r", t("new term: reduction factor, 4 in ResNet-50", "새로 추가된 항. 축소 비율. ResNet-50에서는 4")],
                ["k", t("size of the middle kernels", "가운데 kernel의 크기")],
            ]}/>
            <T en={<p>
                For <M x="r = 4"/> and <M x="k = 3"/> the factor is <M x="\tfrac12 + \tfrac{9}{16} = \tfrac{17}{16}"/>, compared with 18 for two 3×3 layers, which is 16.9 times as much.
            </p>} ko={<p>
                <M x="r = 4"/>, <M x="k = 3"/>이면 계수는 <M x="\tfrac12 + \tfrac{9}{16} = \tfrac{17}{16}"/>이다. 3×3 layer 두 개의 계수는 18이므로 16.9배 차이가 난다.
            </p>}/>
            <h3>Depthwise Separable Convolution</h3>
            <T en={<p>
                A depthwise separable convolution is a depthwise <M x="k \times k"/> layer followed by a 1×1 layer (Howard et al., 2017; Chollet, 2016). The number of multiplications relative to an ordinary convolution is
            </p>} ko={<p>
                Depthwise separable convolution은 depthwise <M x="k \times k"/> layer 뒤에 1×1 layer를 둔 것이다(Howard et al., 2017; Chollet, 2016). 일반적인 convolution과 비교한 곱셈 횟수의 비는 다음과 같다.
            </p>}/>
            <Equation x="\frac{H'W' \left( C k^2 + C C' \right)}{H'W'\, C C' k^2} = \frac{1}{C'} + \frac{1}{k^2}" terms={[
                ["C, C'", t("numbers of input and output maps", "입력 map과 출력 map의 수")],
                ["k", t("kernel size", "kernel 크기")],
                ["H', W'", t("height and width of the output maps", "출력 map의 높이와 너비")],
            ]}/>
            <T en={<p>
                For <M x="k = 3"/> and many maps the ratio is close to <M x="\tfrac19"/>. The reduction restricts the set of functions, and the restriction can be stated exactly.
            </p>} ko={<p>
                <M x="k = 3"/>이고 map이 많으면 이 비는 <M x="\tfrac19"/>에 가깝다. 비용이 줄어드는 대신 표현할 수 있는 함수가 제한되며, 그 제한은 정확하게 나타낼 수 있다.
            </p>}/>
            <Theorem title={t("rank of a separable convolution", "separable convolution의 rank")}>
                <T en={<p>
                    For an ordinary convolution, let <M x="W_i \in \mathbb{R}^{C' \times k^2}"/> hold the kernels that read input map <M x="i"/>, one row per output map. A depthwise layer with <M x="m"/> kernels per input map followed by a 1×1 layer, without an activation function between them, computes the same function for suitable
                    weights if and only if <M x="\operatorname{rank} W_i \le m"/> for every <M x="i"/>.
                </p>} ko={<p>
                    일반적인 convolution에서 입력 map <M x="i"/>를 읽는 kernel들을 출력 map마다 한 행으로 놓은 행렬을 <M x="W_i \in \mathbb{R}^{C' \times k^2}"/>라 하자. 입력 map마다 kernel이 <M x="m"/>개인 depthwise layer 뒤에 activation function 없이 1×1 layer를 둔 구조가 적절한 weight에서
                    같은 함수를 계산할 필요충분조건은 모든 <M x="i"/>에 대해 <M x="\operatorname{rank} W_i \le m"/>인 것이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="d_{i,1}, \dots, d_{i,m} \in \mathbb{R}^{k^2}"/> be the depthwise kernels of map <M x="i"/>, and <M x="p_{o,i,j}"/> the 1×1 weights that read their outputs. Both layers are linear, so output <M x="o"/> applies to map <M x="i"/> the kernel <M x="\sum_j p_{o,i,j}\, d_{i,j}"/>. In matrix form{" "}
                    <M x="W_i = P_i D_i"/> with <M x="P_i \in \mathbb{R}^{C' \times m}"/> and <M x="D_i \in \mathbb{R}^{m \times k^2}"/>. Such a product has a rank of at most <M x="m"/>, and every matrix with a rank of at most <M x="m"/> has such a factorization.
                </p>} ko={<p>
                    <M x="d_{i,1}, \dots, d_{i,m} \in \mathbb{R}^{k^2}"/>을 map <M x="i"/>의 depthwise kernel, <M x="p_{o,i,j}"/>를 그 출력을 읽는 1×1 weight라 하자. 두 layer가 모두 선형이므로 출력 <M x="o"/>가 map <M x="i"/>에 적용하는 kernel은{" "}
                    <M x="\sum_j p_{o,i,j}\, d_{i,j}"/>이다. 행렬로 쓰면 <M x="W_i = P_i D_i"/>이고 <M x="P_i \in \mathbb{R}^{C' \times m}"/>, <M x="D_i \in \mathbb{R}^{m \times k^2}"/>이다. 이러한 곱의 rank는 <M x="m"/> 이하이며, rank가 <M x="m"/> 이하인 모든 행렬은 이렇게
                    분해된다.
                </p>}/>
            </Proof>
            <Example title={t("two kernels on one map", "map 하나에 적용하는 kernel 두 개")}>
                <T en={<p>
                    One output smooths with <M x="(1, 2, 1)"/> and another differentiates with <M x="(-1, 0, 1)"/>. The rows are orthogonal with squared norms 6 and 2, so <M x="W_1"/> has rank 2 and squared singular values 6 and 2. With one depthwise kernel per map, the best approximation keeps the smoothing kernel and loses the
                    derivative, a quarter of the total squared weight. Two depthwise kernels per map represent both. The kernels <M x="(1, 2, 1)"/> and <M x="(2, 4, 2)"/> have rank 1, and one is enough.
                </p>} ko={<p>
                    한 출력은 <M x="(1, 2, 1)"/>로 평활화하고 다른 출력은 <M x="(-1, 0, 1)"/>로 미분한다고 하자. 두 행은 직교하고 norm의 제곱은 6과 2이므로, <M x="W_1"/>의 rank는 2이고 singular value의 제곱은 6과 2이다. Map마다 depthwise kernel이 하나이면 가장 좋은 근사는 평활화 kernel만 유지하고 미분
                    kernel을 잃는다. 잃는 양은 전체 weight 제곱합의 4분의 1이다. Map마다 depthwise kernel이 두 개이면 둘 다 표현할 수 있다. Kernel <M x="(1, 2, 1)"/>과 <M x="(2, 4, 2)"/>는 rank가 1이므로 하나로 충분하다.
                </p>}/>
            </Example>
            <h3>{t("Inverted Bottleneck", "Inverted bottleneck")}</h3>
            <T en={<p>
                In MobileNetV2 (Sandler et al., 2018) the depthwise kernels work on a larger number of maps than the input and output of the block have, because depthwise layers are cheap. A ConvNeXt block (Liu et al., 2022) applies a 7×7 depthwise layer first and then two 1×1 layers with <M x="4C"/> maps between them. It has{" "}
                <M x="49C + 8C^2"/> weights. For <M x="C = 96"/> the 7×7 kernels have 4,704 weights and the 1×1 layers 73,728.
            </p>} ko={<p>
                Depthwise layer는 비용이 작으므로, MobileNetV2(Sandler et al., 2018)에서는 block의 입력과 출력보다 더 많은 map에 depthwise kernel을 적용한다. ConvNeXt block(Liu et al., 2022)은 먼저 7×7 depthwise layer를 적용하고, 이어서 사이에 map이 <M x="4C"/>개인 1×1 layer 두 개를 적용한다. Weight는{" "}
                <M x="49C + 8C^2"/>개이다. <M x="C = 96"/>이면 7×7 kernel의 weight는 4,704개, 1×1 layer의 weight는 73,728개이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Weights and multiplications of one block with 256 input and output maps of size 14×14, without bias and normalization", "표 1. 입력과 출력이 14×14 크기의 map 256개인 block 하나의 weight 수와 곱셈 횟수. Bias와 normalization은 제외한다")}</caption>
                <thead><tr><th>block</th><th>{t("weights", "weight의 수")}</th><th>{t("multiplications", "곱셈 횟수")}</th><th>{t("growth of R", "R의 증가")}</th></tr></thead>
                <tbody>
                    <tr><th>3×3</th><td>589,824</td><td>115.6 M</td><td>2</td></tr>
                    <tr><th>3×3, 3×3</th><td>1,179,648</td><td>231.2 M</td><td>4</td></tr>
                    <tr><th>bottleneck, <M x="r = 4"/></th><td>69,632</td><td>13.6 M</td><td>2</td></tr>
                    <tr><th>depthwise separable, 3×3</th><td>67,840</td><td>13.3 M</td><td>2</td></tr>
                    <tr><th>ConvNeXt, 7×7</th><td>536,832</td><td>105.2 M</td><td>6</td></tr>
                </tbody>
            </table>

            <h2>{t("Residual Connections and the Gradient", "Residual connection과 gradient")}</h2>
            <T en={<p>
                In ResNet, EfficientNet and ConvNeXt, the input of a block is added to its output, <M x="x_l = x_{l-1} + F_l(x_{l-1})"/>. The page <PageLink slug="normalization"/> expands the gradient of such a network into paths and shows why the blocks also need normalization. The following bound states the difference from a
                network without these connections.
            </p>} ko={<p>
                ResNet, EfficientNet, ConvNeXt는 block의 입력을 출력에 더하여 <M x="x_l = x_{l-1} + F_l(x_{l-1})"/>을 계산한다. <PageLink slug="normalization"/> 페이지에서는 이러한 신경망의 gradient를 경로로 전개하고, block에 normalization도 필요한 이유를 설명한다. 다음 부등식은 이
                연결이 없는 신경망과의 차이를 나타낸다.
            </p>}/>
            <Theorem title={t("bounds on the gradient", "gradient의 상한과 하한")}>
                <T en={<p>
                    Let <M x="J_l"/> be the Jacobian of <M x="F_l"/> with <M x="\lVert J_l \rVert_2 \le c < 1"/> for <M x="n"/> blocks, and let <M x="\delta_n"/> be the derivative of the loss by <M x="x_n"/>. Then
                </p>} ko={<p>
                    Block <M x="n"/>개에서 <M x="F_l"/>의 Jacobian <M x="J_l"/>이 <M x="\lVert J_l \rVert_2 \le c < 1"/>을 만족하고, <M x="\delta_n"/>이 loss를 <M x="x_n"/>으로 미분한 값이라 하자. 그러면 다음이 성립한다.
                </p>}/>
                <Equation x="\begin{aligned} \text{residual:} \quad & (1 - c)^n \lVert \delta_n \rVert \le \lVert \delta_0 \rVert \le (1 + c)^n \lVert \delta_n \rVert \\ \text{plain:} \quad & \lVert \delta_0 \rVert \le c^n \lVert \delta_n \rVert \end{aligned}" terms={[
                    ["\\delta_0, \\delta_n", t("derivatives of the loss by the input of the first and the output of the last block", "첫 block의 입력과 마지막 block의 출력에 대한 loss의 미분")],
                    ["c", t("bound on the spectral norm of the Jacobians of the residual functions", "residual function의 Jacobian의 spectral norm에 대한 상한")],
                    ["n", t("number of blocks", "block의 수")],
                    ["\\text{residual}, \\text{plain}", t("network with and without the addition of the input", "입력을 더하는 신경망과 더하지 않는 신경망")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Backpropagation gives <M x="\delta_{l-1} = \delta_l + J_l^{\top} \delta_l"/>. The triangle inequality and <M x="\lVert J_l^{\top} \delta_l \rVert \le c \lVert \delta_l \rVert"/> yield <M x="(1 - c) \lVert \delta_l \rVert \le \lVert \delta_{l-1} \rVert \le (1 + c) \lVert \delta_l \rVert"/>. Without the
                    connection <M x="\delta_{l-1} = J_l^{\top} \delta_l"/>. Applying the inequalities <M x="n"/> times gives the statement.
                </p>} ko={<p>
                    Backpropagation에 의해 <M x="\delta_{l-1} = \delta_l + J_l^{\top} \delta_l"/>이다. 삼각부등식과 <M x="\lVert J_l^{\top} \delta_l \rVert \le c \lVert \delta_l \rVert"/>에서{" "}
                    <M x="(1 - c) \lVert \delta_l \rVert \le \lVert \delta_{l-1} \rVert \le (1 + c) \lVert \delta_l \rVert"/>를 얻는다. 연결이 없으면 <M x="\delta_{l-1} = J_l^{\top} \delta_l"/>이다. 각 부등식을 <M x="n"/>번 적용하면 정리가 성립한다.
                </p>}/>
            </Proof>
            <T en={<p>
                For <M x="n = 50"/> and <M x="c = 0.1"/> the gradient keeps at least the fraction <M x="0.9^{50} = 0.005"/> of its norm, and without the connections at most <M x="10^{-50}"/>. The identity requires that input and output have the same shape. Where a stage halves the maps and doubles their number, ResNet uses a 1×1 convolution with stride 2 on the
                shortcut instead. ResNet-50 has four such projections among its 16 blocks. He et al. (2016a) report the effect on ImageNet: with 34 instead of 18 layers, the top-1 error of the network without shortcuts rises from 27.94% to 28.54%, and with shortcuts it falls from 27.88% to 25.03%.
            </p>} ko={<p>
                <M x="n = 50"/>, <M x="c = 0.1"/>이면 gradient의 norm은 적어도 <M x="0.9^{50} = 0.005"/>의 비율로 유지되지만, 연결이 없으면 많아야 <M x="10^{-50}"/>이다. 입력을 그대로 더하려면 입력과 출력의 크기가 같아야 한다. Map의 크기가 절반이 되고 수가 두 배가 되는 곳에서 ResNet은 shortcut에 stride가 2인 1×1 convolution을
                사용한다. ResNet-50의 block 16개 중 네 개에 이러한 projection이 있다. He et al.(2016a)이 보고한 ImageNet top-1 error는 다음과 같다. Layer를 18개에서 34개로 늘리면 shortcut이 없는 신경망에서는 27.94%에서 28.54%로 증가하고, shortcut이 있는 신경망에서는 27.88%에서 25.03%로 감소한다.
            </p>}/>

            <h2>{t("Published Architectures", "발표된 architecture")}</h2>
            <T en={<ul>
                <li><strong>VGG</strong> (Simonyan &amp; Zisserman, 2014) uses only 3×3 kernels, as the second theorem suggests, and doubles the maps after each pooling layer. Its three fully connected layers contain 124 of its 138 million parameters.</li>
                <li><strong>GoogLeNet</strong> (Szegedy et al., 2014) applies kernels of several sizes in parallel and reduces the number of maps with 1×1 layers first. In place of large fully connected layers it averages each map over all positions, which is called global average pooling (Lin et al., 2013). The classifier then has one weight per map and class, and
                    the network accepts images of any size.</li>
                <li><strong>ResNet</strong> (He et al., 2016a) adds residual connections and, from 50 layers on, bottleneck blocks.</li>
                <li><strong>MobileNet</strong> (Howard et al., 2017) replaces all convolutions except the first by depthwise separable ones.</li>
                <li><strong>EfficientNet</strong> (Tan &amp; Le, 2019) combines inverted bottlenecks with squeeze-and-excitation (Hu et al., 2018), which multiplies each map by a factor computed from the averages of all maps, and scales the network as described in the next section.</li>
                <li><strong>ConvNeXt</strong> (Liu et al., 2022) starts from ResNet-50 and adopts choices of vision transformers (<PageLink slug="vision-transformer"/>) step by step: a first layer that divides the image into 4×4 patches, 7×7 depthwise kernels, inverted bottlenecks, fewer activation functions and layer normalization.</li>
            </ul>} ko={<ul>
                <li><strong>VGG</strong>(Simonyan &amp; Zisserman, 2014)는 두 번째 정리가 시사하는 대로 3×3 kernel만 사용하고, pooling layer를 지날 때마다 map의 수를 두 배로 늘린다. 파라미터 1억 3,800만 개 중 1억 2,400만 개가 fully connected layer 세 개에 있다.</li>
                <li><strong>GoogLeNet</strong>(Szegedy et al., 2014)은 크기가 다른 여러 kernel을 병렬로 적용하며, 그 전에 1×1 layer로 map의 수를 줄인다. 큰 fully connected layer 대신 각 map을 모든 위치에 대해 평균하며, 이를 global average pooling이라고 한다(Lin et al., 2013). 이렇게 하면 classifier의 weight가 map과 class의
                    쌍마다 하나씩이고, 임의의 크기의 이미지를 입력할 수 있다.</li>
                <li><strong>ResNet</strong>(He et al., 2016a)은 residual connection을 추가하고, layer가 50개 이상인 신경망에서는 bottleneck block을 사용한다.</li>
                <li><strong>MobileNet</strong>(Howard et al., 2017)은 첫 layer를 제외한 모든 convolution을 depthwise separable convolution으로 바꾼다.</li>
                <li><strong>EfficientNet</strong>(Tan &amp; Le, 2019)은 inverted bottleneck에 squeeze-and-excitation(Hu et al., 2018)을 결합하고, 다음 절에서 설명하는 방법으로 신경망의 크기를 조절한다. Squeeze-and-excitation은 모든 map의 평균값에서 계산한 계수를 각 map에 곱한다.</li>
                <li><strong>ConvNeXt</strong>(Liu et al., 2022)는 ResNet-50에서 출발하여 vision transformer(<PageLink slug="vision-transformer"/>)의 설계를 하나씩 도입한다. 이미지를 4×4 patch로 나누는 첫 layer, 7×7 depthwise kernel, inverted bottleneck, 더 적은 activation function, layer normalization이 그 예이다.</li>
            </ul>}/>
            <table>
                <caption>{t("Table 2. Cost for a 224×224 image, computed by the code of this page from the layer lists, with R and 4σ of the last block in pixels. The last column is not a measurement of this site. It repeats the ImageNet top-1 accuracy reported in the cited paper: He et al. (2016a), Table 3, 10-crop, for the first three rows, and the papers of the networks for the others", "표 2. 224×224 이미지에 대한 비용. 이 페이지의 코드로 layer 목록에서 계산했으며, R과 4σ는 마지막 block에서의 값(픽셀)이다. 마지막 열은 이 사이트에서 측정한 값이 아니라 인용한 논문에 보고된 ImageNet top-1 정확도이다. 처음 세 행은 He et al.(2016a)의 Table 3(10-crop), 나머지는 각 신경망의 논문에서 인용했다")}</caption>
                <thead><tr><th/><th>{t("parameters", "파라미터")}</th><th>{t("multiplications", "곱셈 횟수")}</th><th><M x="R"/></th><th><M x="4\sigma"/></th><th>{t("reported top-1", "보고된 top-1")}</th></tr></thead>
                <tbody>
                    <tr><th>VGG-16 (2014)</th><td>138,357,544</td><td>15.47 G</td><td>212</td><td>111</td><td>71.9%</td></tr>
                    <tr><th>ResNet-34 (2015)</th><td>21,797,672</td><td>3.66 G</td><td>899</td><td>217</td><td>75.5%</td></tr>
                    <tr><th>ResNet-50 (2015)</th><td>25,557,032</td><td>3.86 G</td><td>483</td><td>162</td><td>77.2%</td></tr>
                    <tr><th>MobileNet (2017)</th><td>4,231,976</td><td>0.57 G</td><td>315</td><td>171</td><td>70.6%</td></tr>
                    <tr><th>EfficientNet-B0 (2019)</th><td>5,288,548</td><td>0.39 G</td><td>851</td><td>300</td><td>77.1%</td></tr>
                    <tr><th>ConvNeXt-T (2022)</th><td>28,589,128</td><td>4.46 G</td><td>1688</td><td>426</td><td>82.1%</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The computed costs agree with the values in the papers. The accuracies are not comparable in all respects, because the training procedures differ. Liu et al. (2022) trained ResNet-50 with their modern procedure and obtained 78.8% instead of 76.1%, without any change of the architecture. The squeeze-and-excitation layers read the whole map, and{" "}
                <M x="R"/> and <M x="\sigma"/> ignore them. A field larger than the image means that units see all of it and that the padding contributes to every unit.
            </p>} ko={<p>
                계산한 비용은 논문의 값과 일치한다. 정확도는 학습 방법이 서로 달라 모든 면에서 비교할 수 있는 값은 아니다. Liu et al.(2022)은 구조를 바꾸지 않고 ResNet-50을 최근의 학습 방법으로 학습하여 정확도를 76.1%에서 78.8%로 높였다. Squeeze-and-excitation layer는 map 전체를 읽지만 <M x="R"/>과 <M x="\sigma"/>의 계산에서는 제외했다.
                Receptive field가 이미지보다 크면 unit이 이미지 전체를 보며, 모든 unit에 padding의 영향이 포함된다.
            </p>}/>

            <h2>Compound Scaling</h2>
            <T en={<p>
                A network can be enlarged by more layers, by more maps per layer or by a larger input image. If these are multiplied by <M x="d"/>, <M x="w"/> and <M x="r"/>, the number of ordinary or 1×1 convolution layers grows by <M x="d"/>, the product <M x="C C'"/> by <M x="w^2"/> and the number of positions <M x="H'W'"/> by{" "}
                <M x="r^2"/>. The multiplications therefore grow by <M x="d\, w^2 r^2"/>. Tan and Le (2019) scale all three with one coefficient:
            </p>} ko={<p>
                신경망은 layer의 수, layer당 map의 수, 입력 이미지의 크기를 늘려 키울 수 있다. 각각 <M x="d"/>, <M x="w"/>, <M x="r"/>배로 하면, 일반적인 convolution 또는 1×1 convolution에서 layer의 수는 <M x="d"/>배, 곱 <M x="C C'"/>은 <M x="w^2"/>배, 위치의 수 <M x="H'W'"/>은 <M x="r^2"/>배가 된다. 따라서 곱셈 횟수는{" "}
                <M x="d\, w^2 r^2"/>배가 된다. Tan과 Le(2019)는 계수 하나로 세 값을 함께 조절한다.
            </p>}/>
            <Equation x="d = \alpha^{\phi}, \quad w = \beta^{\phi}, \quad r = \gamma^{\phi}, \qquad \alpha\, \beta^2 \gamma^2 \approx 2, \quad \alpha, \beta, \gamma \ge 1" terms={[
                ["d, w, r", t("new terms: factors for depth, width and resolution", "새로 추가된 항. depth, width, resolution에 대한 배율")],
                ["\\alpha, \\beta, \\gamma", t("new terms: constants found by a grid search on the small network, 1.2, 1.1 and 1.15 for EfficientNet-B0", "새로 추가된 항. 작은 신경망에서 grid search로 정한 상수. EfficientNet-B0에서는 1.2, 1.1, 1.15")],
                ["\\phi", t("new term: compound coefficient. The cost grows by about 2 to the power φ", "새로 추가된 항. compound coefficient. 비용은 약 2의 φ제곱 배가 된다")],
            ]}/>
            <T en={<>
                <p>
                    For the constants of the paper <M x="1.2 \cdot 1.1^2 \cdot 1.15^2 = 1.92"/>. The three factors depend on each other. A larger image shows the same object with more pixels, so the receptive field must grow for the units to see as much of the object, which requires more layers. Finer patterns become visible, which
                    requires more maps. In the experiments of the paper, the gain from scaling only one of the factors diminished earlier than the gain from scaling all three.
                </p>
                <p>
                    The code of this page applies the factors to EfficientNet-B0. Doubling only the depth multiplies the multiplications by 2.03, the width factor <M x="\sqrt2"/> by 1.93 and the resolution factor <M x="\sqrt2"/> (317 pixels) by 2.03. The law is not exact, because the numbers of layers and maps are rounded and the depthwise layers grow
                    only with <M x="w"/>. For <M x="d = 1.2"/>, <M x="w = 1.1"/> and 258 pixels the factor is 2.57 instead of 1.92, because each stage has only one to four layers, whose number is rounded up.
                </p>
            </>} ko={<>
                <p>
                    논문의 상수에서는 <M x="1.2 \cdot 1.1^2 \cdot 1.15^2 = 1.92"/>이다. 세 배율은 서로 관련되어 있다. 이미지가 커지면 같은 물체가 더 많은 픽셀을 차지하므로, unit이 물체를 같은 비율로 보려면 receptive field가 커져야 하고 따라서 layer가 더 필요하다. 또 더 세밀한 패턴이 보이므로 map도 더 필요하다. 논문의 실험에서는 한
                    배율만 키우면 세 배율을 함께 키울 때보다 정확도의 증가가 일찍 줄어들었다.
                </p>
                <p>
                    이 페이지의 코드로 EfficientNet-B0에 배율을 적용하면, depth만 두 배로 할 때 곱셈 횟수는 2.03배, width를 <M x="\sqrt2"/>배로 할 때 1.93배, resolution을 <M x="\sqrt2"/>배(317 픽셀)로 할 때 2.03배가 된다. Layer와 map의 수를 반올림하고 depthwise layer의 비용은 <M x="w"/>에만 비례하므로 위 관계는 정확하지
                    않다. <M x="d = 1.2"/>, <M x="w = 1.1"/>, 258 픽셀에서는 1.92배가 아니라 2.57배가 된다. 각 단계의 layer가 하나에서 네 개뿐이고 그 수를 올림하기 때문이다.
                </p>
            </>}/>

            <h2>{t("Pretrained Features and Fine-Tuning", "Pretrained feature와 fine-tuning")}</h2>
            <T en={<>
                <p>
                    Labeled images of a new task are often few, whereas large data sets exist for other tasks. In transfer learning, a network is first trained on a large data set (pretraining). The last layer is then replaced by one for the new classes, and the new task is trained in one of two ways:
                </p>
                <ul>
                    <li><strong>Frozen features.</strong> All other weights are kept. Only the new layer is trained, which is the convex problem of the page <PageLink slug="linear-models"/>. The features are computed once per image.</li>
                    <li><strong>Fine-tuning.</strong> All weights are trained, starting from the pretrained values, usually with a small learning rate.</li>
                </ul>
                <p>
                    Yosinski et al. (2014) copied the first layers of one network into another. The first two layers transferred almost without loss. In higher layers frozen features lost accuracy, for two reasons: the features were specific to the first task, and the layers had been separated from the ones they were trained with. Fine-tuning removed the
                    loss, and the networks then generalized better than those trained directly on the new task.
                </p>
                <p>
                    A linear model shows why the starting point matters. The page <PageLink slug="generalization"/> proves that gradient descent from 0 reaches the solution with the smallest norm. From another starting point the same argument applies to the difference from that point.
                </p>
            </>} ko={<>
                <p>
                    새로운 task의 label이 있는 이미지는 적은 경우가 많지만, 다른 task에는 큰 dataset이 있다. Transfer learning에서는 먼저 큰 dataset으로 신경망을 학습한다(pretraining). 그다음 마지막 layer를 새로운 class에 맞는 layer로 바꾸고, 다음 두 방법 중 하나로 새로운 task를 학습한다.
                </p>
                <ul>
                    <li><strong>Frozen feature.</strong> 나머지 weight를 모두 고정하고 새 layer만 학습한다. 이는 <PageLink slug="linear-models"/> 페이지의 convex 문제이다. Feature는 이미지마다 한 번만 계산하면 된다.</li>
                    <li><strong>Fine-tuning.</strong> Pretrained weight에서 시작하여 모든 weight를 학습한다. 보통 작은 learning rate를 사용한다.</li>
                </ul>
                <p>
                    Yosinski et al.(2014)은 한 신경망의 앞쪽 layer들을 다른 신경망에 복사했다. 처음 두 layer는 거의 손실 없이 옮길 수 있었다. 그보다 높은 layer에서는 고정한 feature의 정확도가 떨어졌으며, 원인은 두 가지였다. Feature가 첫 task에 특화되어 있고, 함께 학습한 layer와 분리되었기 때문이다. Fine-tuning을 하면 이 손실이
                    없어졌고, 새로운 task에서 직접 학습한 신경망보다 generalization이 더 좋았다.
                </p>
                <p>
                    시작점이 중요한 이유는 linear model에서 확인할 수 있다. <PageLink slug="generalization"/> 페이지에서는 0에서 시작한 gradient descent가 norm이 가장 작은 해에 도달함을 증명했다. 다른 점에서 시작하면 그 점과의 차이에 같은 논증이 적용된다.
                </p>
            </>}/>
            <Theorem title={t("error after fine-tuning a linear model", "linear model을 fine-tuning한 뒤의 오차")}>
                <T en={<p>
                    Let <M x="y = x^{\top} w_*"/> with <M x="x \in \mathbb{R}^p"/>, and let <M x="n < p"/> examples be drawn from a standard Gaussian distribution. Gradient descent on the squared error from <M x="w_0"/>, with a sufficiently small step, converges to a <M x="w_\infty"/> with
                </p>} ko={<p>
                    <M x="x \in \mathbb{R}^p"/>, <M x="y = x^{\top} w_*"/>이고 표준 Gaussian 분포에서 추출한 example이 <M x="n < p"/>개라 하자. <M x="w_0"/>에서 시작하여 충분히 작은 step으로 squared error에 gradient descent를 적용하면 다음을 만족하는 <M x="w_\infty"/>로 수렴한다.
                </p>}/>
                <Equation x="\mathbb{E}\, \lVert w_\infty - w_* \rVert^2 = \left( 1 - \frac{n}{p} \right) \lVert w_0 - w_* \rVert^2" terms={[
                    ["w_0", t("new term: starting point, the pretrained weights", "새로 추가된 항. 시작점. pretrained weight")],
                    ["w_*", t("new term: weights that generate the labels of the new task", "새로 추가된 항. 새로운 task의 label을 만드는 weight")],
                    ["w_\\infty", t("limit of gradient descent", "gradient descent의 극한")],
                    ["n, p", t("numbers of examples and of weights", "example의 수와 weight의 수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The error <M x="e_t = w_t - w_*"/> follows <M x="e_{t+1} = (I - \eta X^{\top}X)\, e_t"/>. In the row space of <M x="X"/> all eigenvalues of <M x="X^{\top}X"/> are positive and the component of <M x="e_t"/> tends to 0. The orthogonal component never changes. So <M x="e_\infty = (I - \Pi)\, e_0"/> with the orthogonal projection{" "}
                    <M x="\Pi"/> onto the row space, and <M x="\lVert e_\infty \rVert^2 = \lVert e_0 \rVert^2 - e_0^{\top} \Pi\, e_0"/>. The Gaussian distribution is invariant under rotations, hence <M x="\mathbb{E}[\Pi]"/> commutes with all rotations and is a multiple of the identity. Its trace is the rank <M x="n"/>, so{" "}
                    <M x="\mathbb{E}[\Pi] = \tfrac{n}{p} I"/>.
                </p>} ko={<p>
                    오차 <M x="e_t = w_t - w_*"/>는 <M x="e_{t+1} = (I - \eta X^{\top}X)\, e_t"/>를 따른다. <M x="X"/>의 row space에서는 <M x="X^{\top}X"/>의 eigenvalue가 모두 양수이므로 <M x="e_t"/>의 성분이 0으로 수렴하고, 이에 직교하는 성분은 변하지 않는다. 따라서 row space로의 orthogonal projection <M x="\Pi"/>에 대해{" "}
                    <M x="e_\infty = (I - \Pi)\, e_0"/>이고 <M x="\lVert e_\infty \rVert^2 = \lVert e_0 \rVert^2 - e_0^{\top} \Pi\, e_0"/>이다. Gaussian 분포는 회전에 대해 불변이므로 <M x="\mathbb{E}[\Pi]"/>는 모든 회전과 교환되며, 따라서 identity의 상수배이다. Trace가 rank <M x="n"/>과 같으므로{" "}
                    <M x="\mathbb{E}[\Pi] = \tfrac{n}{p} I"/>이다.
                </p>}/>
            </Proof>
            <T en={<p>
                Pretraining helps if its weights are closer to <M x="w_*"/> than the usual starting point, and the advantage vanishes as <M x="n"/> approaches <M x="p"/>. If the first task is unrelated, <M x="\lVert w_0 - w_* \rVert"/> can be larger than <M x="\lVert w_* \rVert"/>, and pretraining does harm. A measurement on a nonlinear network
                follows. The source task is digit classification with the weights of the page <PageLink slug="cnn"/>. The target task is to distinguish four filled shapes with random rotation, position, size and noise.
            </p>} ko={<p>
                Pretrained weight가 일반적인 시작점보다 <M x="w_*"/>에 가까우면 pretraining이 도움이 되고, <M x="n"/>이 <M x="p"/>에 가까워지면 이득이 사라진다. 첫 task가 관련이 없으면 <M x="\lVert w_0 - w_* \rVert"/>이 <M x="\lVert w_* \rVert"/>보다 클 수 있으며, 이때 pretraining은 오히려 해롭다. 다음은 비선형 신경망에서 측정한
                결과이다. 원래의 task는 숫자 분류이며 <PageLink slug="cnn"/> 페이지의 weight를 사용한다. 새로운 task는 회전, 위치, 크기, noise가 무작위인 네 가지 도형을 구별하는 것이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Accuracy (%) on 1,000 new images of 28×28 pixels after training on n labeled images per class, mean ± standard deviation over 10 training sets. Chance level 25%. Linear classifiers: 300 steps of gradient descent. Training of all weights: 100 steps of Adam with learning rate 0.001 and batches of up to 32 images", "표 3. Class마다 label이 있는 이미지 n장으로 학습한 뒤 28×28 픽셀의 새로운 이미지 1,000장에서 측정한 정확도(%). 학습 집합 10개에 대한 평균 ± 표준편차이며, 무작위로 답하면 25%이다. Linear classifier는 gradient descent 300 step, 모든 weight의 학습은 learning rate 0.001, batch size 32 이하의 Adam 100 step이다")}</caption>
                <thead><tr><th>n</th>{[1, 2, 5, 10, 20, 50].map((n) => <th key={n}>{n}</th>)}</tr></thead>
                <tbody>
                    <tr><th>{t("linear classifier on pixels", "픽셀에 대한 linear classifier")}</th><td>31.7±2.0</td><td>32.3±2.5</td><td>33.2±1.8</td><td>35.3±1.4</td><td>36.8±1.5</td><td>38.9±2.3</td></tr>
                    <tr><th>{t("frozen random features", "고정한 무작위 feature")}</th><td>34.3±2.3</td><td>35.9±3.9</td><td>40.8±3.1</td><td>46.4±3.4</td><td>46.3±3.1</td><td>49.9±3.2</td></tr>
                    <tr><th>{t("all weights, random start", "모든 weight, 무작위 시작점")}</th><td>34.3±3.2</td><td>37.4±3.6</td><td>41.3±3.1</td><td>47.9±3.7</td><td>52.0±2.5</td><td>54.4±2.0</td></tr>
                    <tr><th>{t("frozen digit features", "고정한 숫자 feature")}</th><td>38.0±3.2</td><td>40.7±3.6</td><td>46.7±3.1</td><td>52.3±3.5</td><td>60.6±2.8</td><td>66.4±1.8</td></tr>
                    <tr><th>{t("fine-tuning from digits", "숫자 weight에서 fine-tuning")}</th><td>37.0±3.6</td><td>39.1±4.3</td><td>45.2±3.4</td><td>52.1±3.1</td><td>61.3±3.3</td><td>67.6±1.8</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The digit features are better than random ones for every <M x="n"/>, although no shape occurs in MNIST. With 50 images per class the difference is 16.5 points. Frozen features and fine-tuning differ by less than their standard deviations. With few labels the frozen features have slightly higher means, and with 20 or more the
                fine-tuned weights do. In practice, frozen features are therefore a first choice for very small sets, and fine-tuning is used when enough labels exist to choose the number of steps and the learning rate on a validation set. The more the images of the two tasks differ, the more layers must be trained.
            </p>} ko={<p>
                MNIST에는 도형이 없지만 숫자로 학습한 feature는 모든 <M x="n"/>에서 무작위 feature보다 좋다. Class마다 50장일 때 차이는 16.5%p이다. Frozen feature와 fine-tuning의 차이는 표준편차보다 작다. Label이 적을 때는 frozen feature의 평균이, 20장 이상에서는 fine-tuning의 평균이 약간 높다. 따라서 데이터가 매우 적으면 frozen
                feature를 먼저 시도하고, validation set에서 step 수와 learning rate를 정할 만큼 label이 있으면 fine-tuning을 사용한다. 두 task의 이미지가 다를수록 더 많은 layer를 학습해야 한다.
            </p>}/>

            <Algorithm code={`def report(layers, N):
    n, C, R, J, σ² ← N, 3, 1, 1, 0
    for (C', k, s, d, g) in layers:
        n ← ⌈n / s⌉                                 # 1
        parameters += C' (C/g · k² + 1)
        multiplications += n² C' C/g · k²           # 2
        R += d (k - 1) J
        σ² += (d J)² (k² - 1) / 12                  # 3
        J, C ← J s, C'                              # 4

def influence(layers, sizes):
    G ← zeros of the output size, 1 at the center   # 5
    for layer l in reverse order:
        G' ← zeros of the input size of l
        for each output position r and tap u:
            G'[s r + d u - padding] += G[r] / k     # 6
        G ← G'
    return G`} steps={[
                {en: <>Size with the padding that keeps the size at stride 1.</>, ko: <>Stride가 1일 때 크기를 유지하는 padding을 사용한 출력 크기이다.</>},
                {en: <>The number of positions enters the multiplications but not the parameters. Early layers therefore dominate the computation and late layers the memory for the weights.</>,
                    ko: <>위치의 수는 곱셈 횟수에만 들어가고 파라미터 수에는 들어가지 않는다. 그래서 앞쪽 layer는 계산량에서, 뒤쪽 layer는 weight의 저장 공간에서 큰 비중을 차지한다.</>},
                {en: <>For a residual block, the sum over its layers is halved.</>, ko: <>Residual block에서는 block 안의 layer에 대한 합의 절반을 더한다.</>},
                {en: <>The spacing changes after the layer has been counted, because the stride affects only the layers that follow.</>, ko: <>Stride는 이후의 layer에만 영향을 주므로 간격은 해당 layer를 계산한 뒤에 바꾼다.</>},
                {en: <>Backpropagation of the derivative 1 of the central unit.</>, ko: <>중앙 unit에 대한 미분 1에서 시작하는 backpropagation이다.</>},
                {en: <>This is the gradient of a convolutional layer for a uniform kernel. The two axes are treated one after the other, with <M x="O(k)"/> operations per position instead of <M x="O(k^2)"/>.</>,
                    ko: <>Kernel이 균일한 convolutional layer의 gradient이다. 두 축을 차례로 계산하면 위치마다 연산 수가 <M x="O(k^2)"/>이 아니라 <M x="O(k)"/>이다.</>},
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                The figure shows every block of a network. For the custom network, increasing the number of blocks widens the orange receptive field faster than the cyan width of the influence, and the residual connection reduces only the latter. Replacing the 3×3 layers by bottleneck or depthwise separable blocks changes the cost at the same
                receptive field. In VGG-16, coloring by multiplications marks the first stages, and coloring by parameters marks the last ones.
            </p>} ko={<p>
                그림은 신경망의 모든 block을 나타낸다. 직접 구성한 구조에서 block의 수를 늘리면 주황색으로 표시한 receptive field가 하늘색으로 표시한 영향의 폭보다 빠르게 넓어지며, residual connection은 후자만 줄인다. 3×3 layer를 bottleneck이나 depthwise separable block으로 바꾸면 비용이 크게 달라진다. VGG-16에서 색의 기준을 곱셈 횟수로
                정하면 앞쪽 단계가, 파라미터로 정하면 뒤쪽 단계가 두드러진다.
            </p>}/>
            <ArchitectureLab/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Cost and time.</strong> The number of multiplications does not determine the running time. Depthwise layers read much memory per multiplication, and their speed on a given processor can be far below that of an ordinary convolution with the same count. The time must be measured on the device.</li>
                <li><strong>Assumptions of the influence.</strong> The theorem uses linear layers and nonnegative kernels. In a trained network the influence depends on the image.</li>
                <li><strong>Accuracy.</strong> Nothing on this page predicts the accuracy of an architecture. The comparison in Table 2 mixes architectures and training procedures.</li>
                <li><strong>Transfer.</strong> Table 3 uses one small network and one pair of tasks. The size of the gain depends on both, and pretraining on unrelated images can give none.</li>
                <li><strong>One output per image.</strong> A classifier states what is in an image and not where. The page <PageLink slug="object-detection"/> adds positions, and the page <PageLink slug="segmentation"/> labels every pixel.</li>
            </ul>} ko={<ul>
                <li><strong>비용과 실행 시간.</strong> 곱셈 횟수가 실행 시간을 결정하지는 않는다. Depthwise layer는 곱셈 한 번당 메모리를 많이 읽으므로, 같은 곱셈 횟수의 일반적인 convolution보다 훨씬 느린 processor도 있다. 실행 시간은 사용할 장치에서 직접 측정해야 한다.</li>
                <li><strong>영향에 대한 가정.</strong> 정리는 선형 layer와 음수가 아닌 kernel을 가정한다. 학습된 신경망에서는 영향이 이미지에 따라 달라진다.</li>
                <li><strong>정확도.</strong> 이 페이지의 결과로 architecture의 정확도를 예측할 수는 없다. 표 2의 비교에는 구조의 차이와 학습 방법의 차이가 섞여 있다.</li>
                <li><strong>Transfer.</strong> 표 3은 작은 신경망 하나와 한 쌍의 task에서 측정한 값이다. 이득의 크기는 둘 모두에 따라 다르며, 관련이 없는 이미지로 pretraining하면 이득이 없을 수 있다.</li>
                <li><strong>이미지마다 출력 하나.</strong> Classifier는 이미지에 무엇이 있는지만 출력하고 위치는 출력하지 않는다. <PageLink slug="object-detection"/> 페이지에서는 위치를 함께 예측하고, <PageLink slug="segmentation"/> 페이지에서는 모든 픽셀에 label을 부여한다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/vision/architectures.py", code: python}, {path: "document/src/engine/architectures.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>M. Lin, Q. Chen, S. Yan, <a href="https://arxiv.org/abs/1312.4400">Network In Network</a>, 2013.</li>
                <li>K. Simonyan, A. Zisserman, <a href="https://arxiv.org/abs/1409.1556">Very Deep Convolutional Networks for Large-Scale Image Recognition</a>, 2014.</li>
                <li>C. Szegedy et al., <a href="https://arxiv.org/abs/1409.4842">Going Deeper with Convolutions</a>, 2014.</li>
                <li>J. Yosinski, J. Clune, Y. Bengio, H. Lipson, <a href="https://arxiv.org/abs/1411.1792">How transferable are features in deep neural networks?</a>, 2014.</li>
                <li>K. He, X. Zhang, S. Ren, J. Sun, <a href="https://arxiv.org/abs/1512.03385">Deep Residual Learning for Image Recognition</a>, CVPR, 2016a.</li>
                <li>F. Chollet, <a href="https://arxiv.org/abs/1610.02357">Xception: Deep Learning with Depthwise Separable Convolutions</a>, 2016.</li>
                <li>W. Luo, Y. Li, R. Urtasun, R. Zemel, <a href="https://arxiv.org/abs/1701.04128">Understanding the Effective Receptive Field in Deep Convolutional Neural Networks</a>, NIPS, 2016.</li>
                <li>A. G. Howard et al., <a href="https://arxiv.org/abs/1704.04861">MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications</a>, 2017.</li>
                <li>M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen, <a href="https://arxiv.org/abs/1801.04381">MobileNetV2: Inverted Residuals and Linear Bottlenecks</a>, 2018.</li>
                <li>J. Hu, L. Shen, S. Albanie, G. Sun, E. Wu, <a href="https://arxiv.org/abs/1709.01507">Squeeze-and-Excitation Networks</a>, 2018.</li>
                <li>M. Tan, Q. V. Le, <a href="https://arxiv.org/abs/1905.11946">EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks</a>, 2019.</li>
                <li>Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, S. Xie, <a href="https://arxiv.org/abs/2201.03545">A ConvNet for the 2020s</a>, 2022.</li>
            </ul>
        </>
    )
}

export default CnnArchitectures
