import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Definition, Example, Proof, Theorem} from "../ui/Statement"
import SegmentationLab from "../views/SegmentationLab"
import convPython from "../../../python/ai/vision/conv.py?raw"
import python from "../../../python/ai/vision/segmentation.py?raw"
import typescript from "../engine/segmentation.ts?raw"

const Segmentation = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                In dense prediction, a network returns one output for every pixel of the image. Semantic segmentation predicts a class per pixel, and other tasks of this kind predict depth or motion. A mobile robot uses such an output to find the drivable ground, and a robot arm to separate an object from the table. The class of a pixel depends on a large
                region around it, but the result must be as fine as the image. This page treats the operations that satisfy both requirements, the losses and measures for classes of very different size, and masks of single objects.
            </p>} ko={<p>
                Dense prediction에서는 신경망이 이미지의 모든 픽셀에 대해 출력을 하나씩 계산한다. Semantic segmentation은 픽셀마다 class를 예측하며, depth나 움직임을 예측하는 task도 여기에 속한다. 이동 로봇은 이 출력으로 주행할 수 있는 바닥을 찾고, 로봇 팔은 물체를 테이블과 구분한다. 픽셀의 class는 주변의 넓은 영역에 따라 정해지지만, 결과는
                이미지와 같은 해상도여야 한다. 이 페이지에서는 두 조건을 함께 만족시키는 연산, 크기가 크게 다른 class에 대한 loss와 평가 지표, 그리고 물체별 mask를 다룬다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <Equation x="f_\theta : \mathbb{R}^{C \times H \times W} \to \mathbb{R}^{K \times H \times W}, \qquad p_{k}(i) = \frac{\exp f_\theta(x)_{k,i}}{\sum_{k'} \exp f_\theta(x)_{k',i}}, \qquad \hat y_i = \operatorname*{arg\,max}_k\, p_k(i)" terms={[
                ["x", t("input image with C channels, height H and width W", "channel이 C개이고 높이가 H, 너비가 W인 입력 이미지")],
                ["f_\\theta", t("network with the parameters θ. It returns K scores per pixel", "파라미터가 θ인 신경망. 픽셀마다 score K개를 출력한다")],
                ["K", t("number of classes, including the background", "배경을 포함한 class의 수")],
                ["i", t("pixel", "픽셀")],
                ["p_k(i)", t("predicted probability of class k at pixel i", "픽셀 i가 class k일 예측 확률")],
                ["\\hat y_i", t("predicted class of pixel i", "픽셀 i의 예측 class")],
            ]}/>
            <T en={<p>
                Semantic segmentation does not distinguish two objects of the same class. Instance segmentation returns a separate mask for each object, and panoptic segmentation (Kirillov et al., 2019) assigns to each pixel a class and, for countable objects, the number of the object.
            </p>} ko={<p>
                Semantic segmentation은 같은 class의 두 물체를 구별하지 않는다. Instance segmentation은 물체마다 별도의 mask를 출력하고, panoptic segmentation(Kirillov et al., 2019)은 픽셀마다 class와, 셀 수 있는 물체이면 물체의 번호까지 부여한다.
            </p>}/>

            <h2>{t("Fully Convolutional Networks", "Fully convolutional network")}</h2>
            <T en={<>
                <p>
                    A classifier can be applied to a window around every pixel, but neighboring windows share most of their computations. Long et al. (2015) avoid the repetition. A fully connected layer on <M x="C"/> maps of size <M x="n \times n"/> computes for each output a weighted sum of all <M x="C n^2"/> values. This is a convolution with an <M x="n \times n"/> kernel at the
                    only position where it fits. On a larger input, the same weights give one output per position, equal to the output of the classifier on the corresponding window if no padding is used. A network that consists only of convolutions, pooling and activation functions is called fully convolutional and accepts images of any size.
                </p>
                <p>
                    The output is coarse, because the strides of the classifier are multiplied. With a total stride of 32 there is one score for 32×32 pixels. Long et al. enlarged the scores by learned upsampling and added scores computed from earlier, finer maps. On a part of the VOC 2011 validation set, the mean IoU rose from 59.4% with stride 32 to 62.4% with stride 16 and
                    62.7% with stride 8.
                </p>
            </>} ko={<>
                <p>
                    모든 픽셀 주변의 window에 classifier를 적용할 수도 있지만, 이웃한 window의 계산은 대부분 중복된다. Long et al.(2015)은 이 중복을 없앴다. 크기가 <M x="n \times n"/>인 map <M x="C"/>개에 적용하는 fully connected layer는 출력마다 <M x="C n^2"/>개 값의 가중합을 계산한다. 이는 <M x="n \times n"/> kernel을 놓을 수 있는 유일한 위치에서의 convolution과 같다.
                    더 큰 입력에 같은 weight를 적용하면 위치마다 출력이 하나씩 나오며, padding이 없으면 해당 window에 classifier를 적용한 결과와 같다. Convolution, pooling, activation function만으로 이루어진 신경망을 fully convolutional network라고 하며, 임의의 크기의 이미지를 입력할 수 있다.
                </p>
                <p>
                    Classifier의 stride가 모두 곱해지므로 출력의 해상도는 낮다. 전체 stride가 32이면 32×32 픽셀마다 score가 하나이다. Long et al.은 학습한 upsampling으로 score를 확대하고, 해상도가 더 높은 앞쪽 map에서 계산한 score를 더했다. VOC 2011 validation set의 일부에서 mean IoU는 stride 32에서 59.4%, stride 16에서 62.4%, stride 8에서 62.7%였다.
                </p>
            </>}/>

            <h2>Transposed Convolution</h2>
            <T en={<p>
                A convolution with stride <M x="s"/> is a linear map from a fine signal to a coarse one. Learned upsampling needs a linear map in the opposite direction with the same kind of weight sharing. Writing out one axis and one map, with <M x="(Kx)_r = \sum_u w_u\, x_{sr + u - P}"/>, the matrix of the layer is <M x="K_{r,i} = w_{i - sr + P}"/>, where weights outside the
                kernel are 0.
            </p>} ko={<p>
                Stride가 <M x="s"/>인 convolution은 해상도가 높은 신호를 낮은 신호로 바꾸는 선형 변환이다. 학습할 수 있는 upsampling에는 weight를 같은 방식으로 공유하면서 반대 방향으로 가는 선형 변환이 필요하다. 한 축과 map 하나만 쓰면 <M x="(Kx)_r = \sum_u w_u\, x_{sr + u - P}"/>이므로, layer의 행렬은 <M x="K_{r,i} = w_{i - sr + P}"/>이다. Kernel 밖의 weight는 0으로 본다.
            </p>}/>
            <Definition title="transposed convolution">
                <Equation x="(K^{\top} y)_i = \sum_{r} w_{i - sr + P}\; y_r, \qquad n' = s\,(n - 1) + k - 2P" terms={[
                    ["y", t("input with n values", "값이 n개인 입력")],
                    ["K^{\\top} y", t("output with n′ values", "값이 n′개인 출력")],
                    ["w", t("kernel with k weights, numbered 0, …, k − 1", "weight가 k개인 kernel. 번호는 0, …, k − 1이다")],
                    ["s, P", t("stride and padding of the convolution K", "convolution K의 stride와 padding")],
                    ["r, i", t("positions in the input and in the output", "입력의 위치와 출력의 위치")],
                ]}/>
            </Definition>
            <T en={<p>
                Every input value <M x="y_r"/> adds a copy of the kernel, multiplied by <M x="y_r"/>, to the output at the positions <M x="sr - P, \dots, sr - P + k - 1"/>. Between the first and the last copy lie <M x="s(n-1)"/> positions, the last copy has the width <M x="k"/>, and <M x="P"/> values are removed at both ends, which gives <M x="n'"/>.
            </p>} ko={<p>
                각 입력 값 <M x="y_r"/>는 <M x="y_r"/>를 곱한 kernel을 출력의 위치 <M x="sr - P, \dots, sr - P + k - 1"/>에 더한다. 첫 kernel과 마지막 kernel은 <M x="s(n-1)"/>만큼 떨어져 있고, 마지막 kernel의 폭은 <M x="k"/>이며, 양 끝에서 <M x="P"/>개의 값을 제거하므로 <M x="n'"/>의 식이 나온다.
            </p>}/>
            <Theorem title={t("adjoint of the convolution", "convolution의 adjoint")}>
                <T en={<p>
                    For all <M x="x \in \mathbb{R}^{n'}"/> and <M x="y \in \mathbb{R}^{n}"/>, <M x="\langle Kx, y \rangle = \langle x, K^{\top} y \rangle"/>. The transposed convolution is the map that backpropagation applies to the gradient of the output of the convolution <M x="K"/>, and backpropagation through a transposed convolution is the convolution <M x="K"/>.
                </p>} ko={<p>
                    모든 <M x="x \in \mathbb{R}^{n'}"/>과 <M x="y \in \mathbb{R}^{n}"/>에 대해 <M x="\langle Kx, y \rangle = \langle x, K^{\top} y \rangle"/>이다. Transposed convolution은 convolution <M x="K"/>의 출력에 대한 gradient에 backpropagation이 적용하는 변환이며, transposed convolution의 backpropagation은 convolution <M x="K"/>이다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Insert the definition and substitute <M x="i = sr + u - P"/>: <M x="\langle Kx, y \rangle = \sum_r y_r \sum_u w_u x_{sr+u-P} = \sum_i x_i \sum_r w_{i - sr + P}\, y_r = \langle x, K^{\top}y \rangle"/>. Terms with <M x="i"/> outside the signal vanish on both sides, since the padding is 0. For a loss <M x="L"/> of <M x="z = Kx"/>, the chain rule gives{" "}
                    <M x="\partial L / \partial x_i = \sum_r K_{r,i}\, \partial L/\partial z_r"/>, that is <M x="\nabla_x L = K^{\top} \nabla_z L"/>. The last statement follows from <M x="(K^{\top})^{\top} = K"/>. With several maps and two axes the sums run over more indices, and the argument is the same.
                </p>} ko={<p>
                    정의를 대입하고 <M x="i = sr + u - P"/>로 치환하면 <M x="\langle Kx, y \rangle = \sum_r y_r \sum_u w_u x_{sr+u-P} = \sum_i x_i \sum_r w_{i - sr + P}\, y_r = \langle x, K^{\top}y \rangle"/>이다. Padding이 0이므로 <M x="i"/>가 신호 밖에 있는 항은 양변에서 모두 0이다. <M x="z = Kx"/>의 loss <M x="L"/>에 대해 chain rule을 적용하면{" "}
                    <M x="\partial L / \partial x_i = \sum_r K_{r,i}\, \partial L/\partial z_r"/>, 즉 <M x="\nabla_x L = K^{\top} \nabla_z L"/>이다. 마지막 주장은 <M x="(K^{\top})^{\top} = K"/>에서 나온다. Map이 여러 개이고 축이 두 개이면 합의 index가 늘어날 뿐 증명은 같다.
                </p>}/>
            </Proof>
            <Example title={t("three values become five", "값 세 개를 다섯 개로 확대")}>
                <Equation x="K = \begin{pmatrix} 2 & 3 & 0 & 0 & 0 \\ 0 & 1 & 2 & 3 & 0 \\ 0 & 0 & 0 & 1 & 2 \end{pmatrix}, \qquad K^{\top} \begin{pmatrix} 1 \\ 0 \\ 2 \end{pmatrix} = (2, 3, 0, 2, 4)^{\top}" terms={[
                    ["K", t("matrix of the convolution with w = (1, 2, 3), stride 2 and padding 1 on five values", "값 다섯 개에 대한 convolution의 행렬. w = (1, 2, 3), stride 2, padding 1")],
                ]}/>
                <T en={<p>
                    The value 1 adds the kernel around position 0, where its first weight is cut off, and the value 2 adds <M x="(2, 4, 6)"/> around position 4, where the last is cut off. The size is <M x="2 \cdot 2 + 3 - 2 = 5"/>.
                </p>} ko={<p>
                    값 1은 위치 0을 중심으로 kernel을 더하며 첫 weight는 잘린다. 값 2는 위치 4를 중심으로 <M x="(2, 4, 6)"/>을 더하며 마지막 값이 잘린다. 크기는 <M x="2 \cdot 2 + 3 - 2 = 5"/>이다.
                </p>}/>
            </Example>
            <T en={<>
                <p>The definition has the following special cases and limits.</p>
                <ul>
                    <li><strong>Not an inverse.</strong> <M x="K"/> maps to a smaller space, so <M x="K^{\top}K"/> is not the identity, and no upsampling can restore what was removed. The name deconvolution, which is sometimes used, is misleading.</li>
                    <li><strong>Bilinear interpolation.</strong> For <M x="s = 2"/>, <M x="k = 4"/>, <M x="P = 1"/> and <M x="w = \tfrac14 (1, 3, 3, 1)"/> the input <M x="(0, 4, 8, 12)"/> becomes <M x="(0, 1, 3, 5, 7, 9, 11, 9)"/>, a linear interpolation except at the border. Long et al. use it as the initial value of the kernel.</li>
                    <li><strong>Checkerboard artifacts.</strong> An output position receives contributions from the inputs <M x="r"/> with <M x="0 \le i - sr + P < k"/>. Their number is the same for all inner positions if and only if <M x="s"/> divides <M x="k"/>. For <M x="k = 3"/> and <M x="s = 2"/> it alternates between 1 and 2, which appears as a regular pattern in the output
                        (Odena et al., 2016). A kernel with <M x="k = s"/>, as in the U-Net, has no overlap. Interpolation followed by an ordinary convolution also avoids the uneven overlap.</li>
                </ul>
            </>} ko={<>
                <p>이 정의에는 다음과 같은 특수한 경우와 한계가 있다.</p>
                <ul>
                    <li><strong>역변환이 아니다.</strong> <M x="K"/>는 더 작은 공간으로 가는 변환이므로 <M x="K^{\top}K"/>는 identity가 아니며, 어떤 upsampling도 제거된 정보를 복원할 수 없다. 이 연산을 deconvolution이라고 부르기도 하지만 정확한 이름은 아니다.</li>
                    <li><strong>Bilinear interpolation.</strong> <M x="s = 2"/>, <M x="k = 4"/>, <M x="P = 1"/>, <M x="w = \tfrac14 (1, 3, 3, 1)"/>이면 입력 <M x="(0, 4, 8, 12)"/>는 <M x="(0, 1, 3, 5, 7, 9, 11, 9)"/>가 되며, 경계를 제외하면 선형 보간과 같다. Long et al.은 이 값을 kernel의 초깃값으로 사용했다.</li>
                    <li><strong>Checkerboard artifact.</strong> 출력 위치 <M x="i"/>에는 <M x="0 \le i - sr + P < k"/>인 입력 <M x="r"/>이 기여한다. 이 수가 경계를 제외한 모든 위치에서 같을 필요충분조건은 <M x="s"/>가 <M x="k"/>를 나누는 것이다. <M x="k = 3"/>, <M x="s = 2"/>이면 1과 2가 번갈아 나타나 출력에 규칙적인 무늬가 생긴다(Odena et al., 2016). U-Net처럼 <M x="k = s"/>이면
                        kernel이 겹치지 않는다. 보간한 뒤에 일반적인 convolution을 적용해도 불균일한 겹침을 피할 수 있다.</li>
                </ul>
            </>}/>

            <h2>U-Net</h2>
            <T en={<>
                <p>
                    The encoder of a U-Net (Ronneberger et al., 2015) alternates convolutions and pooling, which enlarges the receptive field and the number of maps and reduces the resolution. The decoder reverses this with transposed convolutions. After each upsampling, the maps of the encoder with the same size are appended to the maps of the decoder, and a
                    convolution combines them. The deep maps provide the class, and these skip connections provide the exact position of the edges, which pooling has removed from the deep path.
                </p>
                <p>
                    The skip connections of the U-Net concatenate maps. They differ from the residual connections of the page <PageLink slug="normalization"/>, which add the input of a block to its output. The original network has 23 convolutional layers and was trained on 30 microscopy images with strong data augmentation. The U-Net on this page has 8, 16, 32 and 48 maps at the
                    sizes 64, 32, 16 and 8, and 86,213 parameters. The page <PageLink slug="diffusion"/> uses the same structure to predict noise.
                </p>
            </>} ko={<>
                <p>
                    U-Net(Ronneberger et al., 2015)의 encoder는 convolution과 pooling을 번갈아 적용한다. 이에 따라 receptive field와 map의 수가 커지고 해상도는 낮아진다. Decoder는 transposed convolution으로 이 과정을 되돌린다. Upsampling할 때마다 크기가 같은 encoder의 map을 decoder의 map 뒤에 이어 붙이고 convolution으로 결합한다. 깊은 map은 class에 대한 정보를 주고, skip
                    connection은 pooling을 거치면서 깊은 경로에서 사라진 경계의 정확한 위치를 전달한다.
                </p>
                <p>
                    U-Net의 skip connection은 map을 이어 붙인다. Block의 입력을 출력에 더하는 <PageLink slug="normalization"/> 페이지의 residual connection과는 다르다. 처음 발표된 신경망은 convolutional layer가 23개이고, 현미경 이미지 30장을 강한 data augmentation과 함께 사용하여 학습했다. 이 페이지의 U-Net은 크기 64, 32, 16, 8에서 map이 8, 16, 32, 48개이고 파라미터는
                    86,213개이다. <PageLink slug="diffusion"/> 페이지에서는 같은 구조로 noise를 예측한다.
                </p>
            </>}/>

            <h2>Dilated Convolution</h2>
            <T en={<p>
                Dilation enlarges the receptive field without reducing the resolution. The weights of the kernel are applied at a distance of <M x="d"/> positions, <M x="z_i = \sum_u w_u\, x_{i + du}"/>, with the same number of weights and multiplications as for <M x="d = 1"/>. Inserting strides of 1 into the theorem of the page <PageLink slug="cnn-architectures"/> gives, for{" "}
                <M x="n"/> layers with 3×3 kernels,
            </p>} ko={<p>
                Dilation을 사용하면 해상도를 낮추지 않고 receptive field를 넓힐 수 있다. Kernel의 weight를 <M x="d"/>칸 간격으로 적용하여 <M x="z_i = \sum_u w_u\, x_{i + du}"/>를 계산하며, weight의 수와 곱셈 횟수는 <M x="d = 1"/>일 때와 같다. <PageLink slug="cnn-architectures"/> 페이지의 정리에 stride 1을 대입하면 3×3 kernel을 쓰는 layer{" "}
                <M x="n"/>개에 대해 다음 식을 얻는다.
            </p>}/>
            <Equation x="R = 1 + 2 \sum_{l=1}^{n} d_l, \qquad d_l = 2^{l-1} \;\Rightarrow\; R = 2^{n+1} - 1" terms={[
                ["R", t("width of the receptive field in pixels", "receptive field의 폭(픽셀)")],
                ["d_l", t("dilation of layer l", "l번째 layer의 dilation")],
                ["n", t("number of layers", "layer의 수")],
            ]}/>
            <T en={<p>
                Doubling the dilation in every layer thus makes the field grow exponentially with depth (Yu &amp; Koltun, 2016). Six layers cover 127 pixels, compared with 13 without dilation. The choice of the dilations matters. If all layers use <M x="d = 2"/>, every path from the input to a unit moves by an even number of pixels, and the unit reads only every second pixel of its
                receptive field. Neighboring outputs then depend on disjoint pixels and can disagree. With the dilations 1, 2, 4 all pixels are used. DeepLab (Chen et al., 2017) replaces the last strides of a classifier by dilation and applies kernels with several dilations in parallel to the last maps. The cost of dilation is memory, because all maps keep the full resolution.
            </p>} ko={<p>
                Layer마다 dilation을 두 배로 늘리면 receptive field가 layer 수에 대해 지수적으로 커진다(Yu &amp; Koltun, 2016). Layer 여섯 개의 폭은 127 픽셀이며, dilation이 없으면 13 픽셀이다. Dilation의 값은 신중히 정해야 한다. 모든 layer에서 <M x="d = 2"/>이면 입력에서 unit으로 가는 모든 경로가 짝수 픽셀만큼 이동하므로, unit은 receptive field의 픽셀을 하나씩 건너뛰어
                읽는다. 이때 이웃한 출력은 서로 겹치지 않는 픽셀에 의존하므로 결과가 일관되지 않을 수 있다. Dilation이 1, 2, 4이면 모든 픽셀을 사용한다. DeepLab(Chen et al., 2017)은 classifier의 마지막 stride들을 dilation으로 바꾸고, dilation이 다른 여러 kernel을 마지막 map에 병렬로 적용한다. 모든 map이 높은 해상도를 유지하므로 메모리 사용량이 늘어난다.
            </p>}/>

            <h2>{t("Measures", "평가 지표")}</h2>
            <T en={<p>
                Let <M x="N_{ab}"/> be the number of pixels of class <M x="a"/> that are predicted as class <M x="b"/>, summed over all test images. The pixel accuracy is <M x="\sum_a N_{aa} / \sum_{a,b} N_{ab}"/>. The usual measure is the mean IoU, which applies the intersection over union of the page <PageLink slug="object-detection"/> to the pixels of each class.
            </p>} ko={<p>
                <M x="N_{ab}"/>를 모든 test 이미지에서 class가 <M x="a"/>이고 <M x="b"/>로 예측한 픽셀의 수라 하자. Pixel accuracy는 <M x="\sum_a N_{aa} / \sum_{a,b} N_{ab}"/>이다. 주로 사용하는 지표는 mean IoU이며, <PageLink slug="object-detection"/> 페이지의 intersection over union을 각 class의 픽셀에 적용한 것이다.
            </p>}/>
            <Equation x="\operatorname{IoU}_a = \frac{N_{aa}}{\sum_b N_{ab} + \sum_b N_{ba} - N_{aa}}, \qquad \mathrm{mIoU} = \frac{1}{K} \sum_{a=1}^{K} \operatorname{IoU}_a" terms={[
                ["N_{ab}", t("number of pixels of class a that are predicted as class b", "class가 a이고 b로 예측한 픽셀의 수")],
                ["\\sum_b N_{ab}", t("number of pixels of class a", "class가 a인 픽셀의 수")],
                ["\\sum_b N_{ba}", t("number of pixels predicted as class a", "a로 예측한 픽셀의 수")],
                ["K", t("number of classes", "class의 수")],
            ]}/>
            <Example title={t("two classes", "class가 두 개인 경우")}>
                <T en={<p>
                    Of four background pixels, three are predicted correctly, and of two object pixels, one. The accuracy is <M x="\tfrac46 = 0.667"/>. The IoU of the background is <M x="3/(4 + 4 - 3) = 0.6"/>, that of the object <M x="1/(2 + 2 - 1) = 0.333"/>, and the mIoU is 0.467. If an object covers 10 of 100 pixels and the network predicts only background, the accuracy is 90%,
                    and the mIoU is <M x="\tfrac12 (0.9 + 0) = 0.45"/>.
                </p>} ko={<p>
                    배경 픽셀 네 개 중 세 개, 물체 픽셀 두 개 중 한 개를 맞혔다고 하자. Accuracy는 <M x="\tfrac46 = 0.667"/>이다. 배경의 IoU는 <M x="3/(4 + 4 - 3) = 0.6"/>, 물체의 IoU는 <M x="1/(2 + 2 - 1) = 0.333"/>이고 mIoU는 0.467이다. 물체가 100 픽셀 중 10 픽셀을 차지하는데 모두 배경으로 예측하면 accuracy는 90%이지만 mIoU는 <M x="\tfrac12 (0.9 + 0) = 0.45"/>이다.
                </p>}/>
            </Example>

            <h2>{t("Cross-Entropy and the Dice Loss", "Cross-entropy와 Dice loss")}</h2>
            <T en={<p>
                The cross-entropy averages <M x="-\log p_{y_i}(i)"/> over the pixels, so a class contributes in proportion to its number of pixels. The Dice loss (Milletari et al., 2016) compares the predicted and the true mask of one class as a whole:
            </p>} ko={<p>
                Cross-entropy는 <M x="-\log p_{y_i}(i)"/>를 모든 픽셀에 대해 평균하므로, 각 class의 기여가 픽셀 수에 비례한다. Dice loss(Milletari et al., 2016)는 한 class의 예측 mask와 정답 mask 전체를 비교한다.
            </p>}/>
            <Equation x="L_{\mathrm{Dice}} = 1 - D, \qquad D = \frac{2 \sum_i p_i g_i}{\sum_i p_i + \sum_i g_i}, \qquad \frac{\partial L_{\mathrm{Dice}}}{\partial p_i} = \frac{D - 2 g_i}{\sum_j p_j + \sum_j g_j}" terms={[
                ["p_i", t("predicted probability of the class at pixel i", "픽셀 i가 이 class일 예측 확률")],
                ["g_i", t("1 if pixel i belongs to the class, otherwise 0", "픽셀 i가 이 class이면 1, 아니면 0")],
                ["D", t("Dice coefficient, between 0 and 1", "Dice coefficient. 0과 1 사이의 값")],
            ]}/>
            <T en={<p>
                Milletari et al. use squares in the denominator. The form above, with sums of probabilities, is also common. The derivative follows from the quotient rule. It is negative for all pixels of the class and positive for all others, and within each group it is the same for every pixel.
            </p>} ko={<p>
                Milletari et al.은 분모에 제곱의 합을 사용한다. 확률의 합을 사용하는 위의 형태도 널리 쓰인다. 미분은 몫의 미분법으로 얻는다. 이 class에 속한 픽셀에서는 모두 음수, 나머지 픽셀에서는 모두 양수이며, 각 집단 안에서는 모든 픽셀에서 같다.
            </p>}/>
            <Theorem title={t("Dice coefficient and IoU", "Dice coefficient와 IoU")}>
                <T en={<p>
                    If all <M x="p_i \in \{0, 1\}"/>, then <M x="D = 2J/(1 + J)"/> with the IoU <M x="J"/> of the two masks. Both measures therefore rank the predictions for one image in the same order. Adding pixels with <M x="p_i = g_i = 0"/> changes neither <M x="D"/> nor its derivatives.
                </p>} ko={<p>
                    모든 <M x="p_i \in \{0, 1\}"/>이면 두 mask의 IoU <M x="J"/>에 대해 <M x="D = 2J/(1 + J)"/>이다. 따라서 한 이미지에 대한 예측들의 순위는 두 지표에서 같다. <M x="p_i = g_i = 0"/>인 픽셀을 추가해도 <M x="D"/>와 그 미분은 변하지 않는다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="I = \sum_i p_i g_i"/> be the intersection and <M x="S = \sum_i p_i + \sum_i g_i"/>. The union is <M x="S - I"/>, so <M x="J = I/(S - I)"/> and <M x="1 + J = S/(S - I)"/>. Hence <M x="2J/(1 + J) = 2I/S = D"/>. This function increases in <M x="J"/>. The additional pixels do not change <M x="I"/> or <M x="S"/>.
                </p>} ko={<p>
                    교집합을 <M x="I = \sum_i p_i g_i"/>, <M x="S = \sum_i p_i + \sum_i g_i"/>라 하자. 합집합은 <M x="S - I"/>이므로 <M x="J = I/(S - I)"/>, <M x="1 + J = S/(S - I)"/>이고 <M x="2J/(1 + J) = 2I/S = D"/>이다. 이 함수는 <M x="J"/>에 대해 증가한다. 추가한 픽셀은 <M x="I"/>와 <M x="S"/>를 바꾸지 않는다.
                </p>}/>
            </Proof>
            <Example title={t("four pixels", "픽셀 네 개")}>
                <T en={<p>
                    Let <M x="g = (1, 0, 0, 0)"/> and <M x="p = (0.4, 0.2, 0.1, 0.1)"/>. Then <M x="D = 0.8/1.8 = 0.444"/> and the loss is 0.556. The derivatives are <M x="(0.444 - 2)/1.8 = -0.864"/> for the first pixel and <M x="0.444/1.8 = 0.247"/> for each of the others. The cross-entropy is <M x="-\tfrac14 (\log 0.4 + \log 0.8 + 2 \log 0.9) = 0.338"/>. With 96 further background
                    pixels of probability 0, the Dice loss remains 0.556, and the cross-entropy decreases to 0.0135.
                </p>} ko={<p>
                    <M x="g = (1, 0, 0, 0)"/>, <M x="p = (0.4, 0.2, 0.1, 0.1)"/>이라 하자. <M x="D = 0.8/1.8 = 0.444"/>이고 loss는 0.556이다. 미분은 첫 픽셀에서 <M x="(0.444 - 2)/1.8 = -0.864"/>, 나머지 픽셀에서 각각 <M x="0.444/1.8 = 0.247"/>이다. Cross-entropy는 <M x="-\tfrac14 (\log 0.4 + \log 0.8 + 2 \log 0.9) = 0.338"/>이다. 확률이 0인 배경 픽셀 96개를 추가하면 Dice
                    loss는 0.556으로 같지만 cross-entropy는 0.0135로 줄어든다.
                </p>}/>
            </Example>
            <T en={<p>
                The invariance to correctly predicted background is the advantage of the Dice loss for small objects. It has two disadvantages. With <M x="p = \sigma(z)"/> for the logistic function <M x="\sigma"/>, the derivative by the score contains the factor <M x="p(1 - p)"/>. A pixel of the class with <M x="p = 0.01"/> receives a derivative close to 0, for a mask of this one pixel <M x="-0.019"/>, where that of the
                cross-entropy is <M x="-0.99"/>. The loss therefore hardly corrects confident errors. If the class does not occur in the image, <M x="D = 0"/> for every prediction with a positive probability, and a constant is usually added to the numerator and the denominator. Many methods use the sum of both losses.
            </p>} ko={<p>
                올바르게 예측한 배경의 양에 영향을 받지 않는다는 것이 작은 물체에서 Dice loss의 장점이다. 단점은 두 가지이다. Logistic function <M x="\sigma"/>에 대해 <M x="p = \sigma(z)"/>이면 score에 대한 미분에 인자 <M x="p(1 - p)"/>가 들어간다. 따라서 이 class에 속하지만 <M x="p = 0.01"/>인 픽셀의 미분은 0에 가깝다. Mask가 이 픽셀 하나일 때 <M x="-0.019"/>이며, cross-entropy에서는 <M x="-0.99"/>이다. 즉 높은
                확신으로 틀린 예측을 거의 고치지 못한다. 또한 이미지에 해당 class가 없으면 양의 확률을 갖는 모든 예측에서 <M x="D = 0"/>이므로, 보통 분자와 분모에 상수를 더한다. 두 loss의 합을 사용하는 방법도 많다.
            </p>}/>

            <h2>{t("Masks of Single Objects", "물체별 mask")}</h2>
            <T en={<>
                <p>
                    <strong>Mask R-CNN</strong> (He et al., 2017) extends the two-stage detector of the page <PageLink slug="object-detection"/>. For each detected box, a small fully convolutional network predicts a mask of 28×28 values for every class, with a separate sigmoid per class. The class is decided by the detector, so the masks of different classes do not compete. With a
                    softmax over the classes the paper reports a mask AP of 24.8 instead of 30.3.
                </p>
                <p>
                    The features of a box are read from a map with stride 16. The preceding method rounded the box to whole cells. A side at <M x="x = 37"/> lies at <M x="37/16 = 2.31"/> cells and was moved to 2, an error of 5 pixels in the image. This is acceptable for a class but not for a mask. RoIAlign computes the values at the exact positions by bilinear interpolation, and
                    the mask AP rose from 26.9 to 30.3.
                </p>
                <p>
                    <strong>Promptable segmentation</strong> does not use a fixed list of classes. The Segment Anything Model (SAM, Kirillov et al., 2023) receives an image and a prompt, which is a point, a box or a mask, and returns the mask of the object at that place. A large image encoder runs once per image. A prompt encoder and a small decoder then answer each prompt in about 50 ms.
                    A point on a shirt can mean the shirt or the person, and therefore the model returns three masks with a predicted IoU, and only the mask with the lowest loss is trained. The loss is a sum of focal and Dice loss with the weights 20 to 1. SAM 2 (Ravi et al., 2024) stores previous frames of a video in a memory, and SAM 3 (Carion et al., 2025) finds all
                    objects that match a short phrase or an example image.
                </p>
                <p>
                    The demo contains a small network of this kind. It is the U-Net above with a fourth input map, which is 1 within two pixels of the selected point. It was trained with the binary cross-entropy to return the visible part of the object under the point.
                </p>
            </>} ko={<>
                <p>
                    <strong>Mask R-CNN</strong>(He et al., 2017)은 <PageLink slug="object-detection"/> 페이지의 two-stage detector를 확장한 것이다. 검출한 box마다 작은 fully convolutional network가 class별로 28×28 크기의 mask를 예측하며, class마다 별도의 sigmoid를 사용한다. Class는 detector가 정하므로 서로 다른 class의 mask가 경쟁하지 않는다. 논문에 따르면 class에 대한
                    softmax를 사용하면 mask AP가 30.3이 아니라 24.8이다.
                </p>
                <p>
                    Box의 feature는 stride가 16인 map에서 읽는다. 이전 방법은 box를 칸 단위로 반올림했다. <M x="x = 37"/>인 변의 위치는 <M x="37/16 = 2.31"/>칸인데 이를 2로 옮기면 이미지에서 5 픽셀의 오차가 생긴다. Class를 예측할 때는 문제가 없지만 mask에서는 큰 오차이다. RoIAlign은 bilinear interpolation으로 정확한 위치의 값을 계산하며, 이로써 mask AP가 26.9에서
                    30.3으로 높아졌다.
                </p>
                <p>
                    <strong>Promptable segmentation</strong>은 정해진 class 목록을 사용하지 않는다. Segment Anything Model(SAM, Kirillov et al., 2023)은 이미지와 prompt(점, box, mask)를 입력으로 받아 그 위치에 있는 물체의 mask를 출력한다. 큰 image encoder는 이미지마다 한 번만 계산하고, prompt encoder와 작은 decoder가 각 prompt를 약 50 ms에 처리한다. 셔츠 위의 점은 셔츠를
                    뜻할 수도 있고 사람을 뜻할 수도 있으므로, 모델은 mask 세 개와 각각의 예측 IoU를 출력하고 loss가 가장 작은 mask만 학습한다. Loss는 focal loss와 Dice loss를 20 대 1의 가중치로 더한 것이다. SAM 2(Ravi et al., 2024)는 비디오의 이전 frame을 memory에 저장하고, SAM 3(Carion et al., 2025)은 짧은 문구나 예시 이미지에 해당하는 모든 물체를 찾는다.
                </p>
                <p>
                    아래 데모에는 이러한 방식의 작은 신경망이 있다. 위의 U-Net에 네 번째 입력 map을 추가한 것으로, 이 map은 선택한 점에서 두 픽셀 이내이면 1이다. 점 아래에 있는 물체의 보이는 부분을 출력하도록 binary cross-entropy로 학습했다.
                </p>
            </>}/>

            <Algorithm code={`def unet(image):
    x, kept ← image, []
    for l = 1 … 3:                               # encoder
        x ← relu(conv(relu(conv(x))))
        kept.append(x)
        x ← max_pool(x)                          # 1
    x ← relu(conv(relu(conv(x))))
    for l = 3 … 1:                               # decoder
        x ← transposed_conv(x, k = 2, stride = 2)  # 2
        x ← relu(conv(concat(x, kept[l])))       # 3
    return conv(x)                               # 4

def transposed_conv(y, w, s, P):
    out ← zeros of size s (n - 1) + k
    for each position r:                         # 5
        out[s r : s r + k] += y[r] · w
    return out without P values at each end`} steps={[
                {en: <>The size halves and the number of maps grows. In the network of this page: 64, 32, 16, 8.</>, ko: <>크기는 절반이 되고 map의 수는 늘어난다. 이 페이지의 신경망에서는 64, 32, 16, 8이다.</>},
                {en: <>With <M x="k = s = 2"/>, <M x="P = 0"/> the size doubles exactly.</>, ko: <><M x="k = s = 2"/>, <M x="P = 0"/>이면 크기가 정확히 두 배가 된다.</>},
                {en: <>The sizes must agree. The image size must therefore be a multiple of 8. The maps in <code>kept</code> also have to be stored until the decoder needs them.</>, ko: <>두 크기가 같아야 하므로 이미지의 크기는 8의 배수여야 한다. 또한 <code>kept</code>의 map은 decoder가 사용할 때까지 저장해야 한다.</>},
                {en: <>One score per class and pixel. No activation function is applied, because the softmax belongs to the loss.</>, ko: <>픽셀과 class마다 score가 하나이다. Softmax는 loss에 포함되므로 activation function을 적용하지 않는다.</>},
                {en: <>The same loops as for the convolution with stride <M x="s"/>, with reading and writing exchanged. Both have the same number of multiplications.</>, ko: <>Stride가 <M x="s"/>인 convolution과 같은 반복문에서 읽기와 쓰기를 바꾼 것이다. 곱셈 횟수도 같다.</>},
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                The images are rendered by the same code as on the page <PageLink slug="object-detection"/> and were not in the training set. Displaying the wrong pixels shows that they lie along the edges, and more of them appear without skip connections. In a scene with two touching shapes of one class, such as image 2, the semantic network marks both with the same color. The network with
                the point prompt returns only the selected one.
            </p>} ko={<p>
                이미지는 <PageLink slug="object-detection"/> 페이지와 같은 코드로 렌더링했으며 학습에 사용하지 않은 것이다. 틀린 픽셀을 표시하면 대부분 물체의 경계에 있고, skip connection이 없으면 더 많아진다. 이미지 2처럼 같은 class의 두 도형이 맞닿은 장면에서 semantic segmentation은 두 도형을 같은 색으로 표시한다. Point prompt를 사용하는 신경망은 선택한 도형만 출력한다.
            </p>}/>
            <SegmentationLab/>

            <h2>{t("Results", "실험 결과")}</h2>
            <table>
                <caption>{t("Table 1. Results (%) on 1,000 new scenes after 2,000 training steps with 32 images each. The two values belong to two trainings with different initial weights. The error near edges is the proportion of wrong pixels among those with a pixel of another class at most two rows and two columns away. The table covers 85.7% of the pixels", "표 1. 이미지 32장씩 2,000 step 학습한 뒤 새로운 장면 1,000장에서 측정한 결과(%). 두 값은 초깃값이 다른 두 번의 학습 결과이다. 경계 부근의 오류는 두 행과 두 열 이내에 다른 class의 픽셀이 있는 픽셀 중 틀린 비율이다. Table이 전체 픽셀의 85.7%를 차지한다")}</caption>
                <thead><tr><th/><th>{t("accuracy", "accuracy")}</th><th>mIoU</th><th>{t("error near edges", "경계 부근의 오류")}</th><th>{t("error elsewhere", "나머지 픽셀의 오류")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("U-Net, cross-entropy", "U-Net, cross-entropy")}</th><td>99.59, 99.60</td><td>95.5, 95.4</td><td>2.10, 2.15</td><td>0.06, 0.04</td></tr>
                    <tr><th>{t("no skip connections, cross-entropy", "skip connection 없음, cross-entropy")}</th><td>98.65, 98.94</td><td>88.0, 90.1</td><td>6.91, 5.82</td><td>0.20, 0.07</td></tr>
                    <tr><th>U-Net, Dice loss</th><td>99.67, 99.67</td><td>96.5, 96.3</td><td>1.72, 1.75</td><td>0.04, 0.04</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Without skip connections, the error near the edges is about three times as large, although the network has only 14% fewer parameters. The accuracy hides this difference, because most pixels belong to the table. The Dice loss gives a slightly higher mIoU than the cross-entropy. The difference is consistent with the theorem above, since the Dice loss is a function of the
                overlap, but it was measured only for these scenes.
            </p>} ko={<p>
                Skip connection이 없으면 파라미터가 14% 적을 뿐인데 경계 부근의 오류는 약 세 배가 된다. 대부분의 픽셀이 table에 속하므로 accuracy에서는 이 차이가 잘 드러나지 않는다. Dice loss의 mIoU는 cross-entropy보다 약간 높다. Dice loss가 겹치는 정도의 함수라는 위의 정리와 부합하지만, 이 장면들에서만 측정한 결과이다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Mean IoU (%) of the masks of single objects in the same scenes, for a random visible pixel of each object as the prompt. One network of each kind", "표 2. 같은 장면에서 물체별 mask의 평균 IoU(%). 각 물체의 보이는 픽셀 하나를 무작위로 골라 prompt로 사용했다. 신경망은 종류마다 하나이다")}</caption>
                <thead><tr><th/><th>{t("2,434 other objects", "그 밖의 물체 2,434개")}</th><th>{t("565 objects that touch one of their own class", "같은 class의 물체와 맞닿은 물체 565개")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("connected region of the semantic result", "semantic segmentation 결과에서 연결된 영역")}</th><td>91.5</td><td>44.9</td></tr>
                    <tr><th>{t("network with a point prompt", "point prompt를 사용하는 신경망")}</th><td>87.3</td><td>73.0</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The connected region around the point is a good mask as long as no object of the same class touches it. For touching objects, it joins them. The network with the prompt was trained to separate objects and is better in this case, but it is less accurate for the other objects. Its loss does not contain the class, and it must decide from one point which region belongs to the object.
            </p>} ko={<p>
                같은 class의 물체와 맞닿아 있지 않으면 점 주변의 연결된 영역이 정확한 mask가 된다. 맞닿은 물체에서는 두 물체가 하나로 합쳐진다. Prompt를 사용하는 신경망은 물체를 구분하도록 학습했으므로 이 경우에 더 정확하지만, 나머지 물체에서는 정확도가 더 낮다. 이 신경망의 loss에는 class가 들어 있지 않으며, 점 하나만으로 어느 영역이 그 물체에 속하는지 정해야 한다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Labels.</strong> A mask requires many times the annotation effort of a box or a class, and human annotators disagree along the edges.</li>
                <li><strong>Independent pixels.</strong> The network assigns each pixel its own distribution, and neither loss compares neighboring pixels. No term prevents holes or isolated pixels in a mask.</li>
                <li><strong>Measures.</strong> The mIoU gives the same weight to every class but, within a class, more weight to large objects. An error of a few pixels that disconnects a narrow passage hardly changes it, although it can matter for the path of a robot.</li>
                <li><strong>Memory.</strong> Maps at full resolution dominate the memory. For large images, networks therefore predict at a quarter of the resolution and interpolate, which limits the accuracy at the edges.</li>
                <li><strong>Distribution.</strong> The networks of this page were trained and tested on rendered scenes from one generator. The measured values do not apply to photographs.</li>
            </ul>} ko={<ul>
                <li><strong>Label.</strong> Mask를 만드는 데는 box나 class보다 훨씬 많은 작업이 필요하며, 경계에서는 사람마다 label이 다르다.</li>
                <li><strong>픽셀의 독립성.</strong> 신경망은 픽셀마다 확률분포를 따로 출력하며, 두 loss 모두 이웃한 픽셀을 서로 비교하지 않는다. Mask에 구멍이나 고립된 픽셀이 생기는 것을 막는 항은 없다.</li>
                <li><strong>지표.</strong> mIoU는 모든 class에 같은 가중치를 주지만, 한 class 안에서는 큰 물체의 가중치가 크다. 좁은 통로를 끊는 몇 픽셀의 오류는 로봇의 경로에 중요할 수 있지만 mIoU는 거의 변하지 않는다.</li>
                <li><strong>메모리.</strong> 원래 해상도의 map이 메모리의 대부분을 차지한다. 그래서 큰 이미지에서는 4분의 1 해상도로 예측한 뒤 보간하며, 이 때문에 경계의 정확도가 제한된다.</li>
                <li><strong>데이터의 분포.</strong> 이 페이지의 신경망은 한 가지 방법으로 렌더링한 장면으로 학습하고 평가했다. 측정값은 실제 사진에는 적용되지 않는다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/vision/segmentation.py", code: python}, {path: "python/ai/vision/conv.py", code: convPython},
                {path: "document/src/engine/segmentation.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>J. Long, E. Shelhamer, T. Darrell, <a href="https://arxiv.org/abs/1411.4038">Fully Convolutional Networks for Semantic Segmentation</a>, 2015.</li>
                <li>O. Ronneberger, P. Fischer, T. Brox, <a href="https://arxiv.org/abs/1505.04597">U-Net: Convolutional Networks for Biomedical Image Segmentation</a>, 2015.</li>
                <li>F. Yu, V. Koltun, <a href="https://arxiv.org/abs/1511.07122">Multi-Scale Context Aggregation by Dilated Convolutions</a>, 2016.</li>
                <li>F. Milletari, N. Navab, S.-A. Ahmadi, <a href="https://arxiv.org/abs/1606.04797">V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation</a>, 2016.</li>
                <li>A. Odena, V. Dumoulin, C. Olah, <a href="https://doi.org/10.23915/distill.00003">Deconvolution and Checkerboard Artifacts</a>, Distill, 2016.</li>
                <li>L.-C. Chen, G. Papandreou, I. Kokkinos, K. Murphy, A. L. Yuille, <a href="https://arxiv.org/abs/1606.00915">DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs</a>, 2017.</li>
                <li>K. He, G. Gkioxari, P. Dollár, R. Girshick, <a href="https://arxiv.org/abs/1703.06870">Mask R-CNN</a>, 2017.</li>
                <li>A. Kirillov, K. He, R. Girshick, C. Rother, P. Dollár, <a href="https://arxiv.org/abs/1801.00868">Panoptic Segmentation</a>, 2019.</li>
                <li>A. Kirillov et al., <a href="https://arxiv.org/abs/2304.02643">Segment Anything</a>, 2023.</li>
                <li>N. Ravi et al., <a href="https://arxiv.org/abs/2408.00714">SAM 2: Segment Anything in Images and Videos</a>, 2024.</li>
                <li>N. Carion et al., <a href="https://arxiv.org/abs/2511.16719">SAM 3: Segment Anything with Concepts</a>, 2025.</li>
            </ul>
        </>
    )
}

export default Segmentation
