import {attentionCost} from "../engine/vit"
import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import VitLab from "../views/VitLab"
import python from "../../../python/ai/vision/vit.py?raw"
import training from "../../../python/ai/vision/train_vit.py?raw"
import typescript from "../engine/vit.ts?raw"

const WIDTH = 96
const WINDOW = 7
const billions = (v: number) => (v / 1e9).toFixed(v < 1e10 ? 2 : 1)

const VisionTransformer = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                The Vision Transformer (ViT) classifies an image with the transformer encoder that was developed for text (Dosovitskiy et al., 2020). It cuts the image into patches and treats them as a sequence of tokens. A convolutional network connects neighboring
                pixels by construction, whereas a ViT has to learn from data which patches belong together. This page derives the patch embedding, states precisely which structure of the image the model ignores, and treats three extensions: attention within windows,
                distillation and register tokens. A small ViT trained on handwritten digits is compared with the CNN of the page <PageLink slug="cnn"/> on equal training data.
            </p>} ko={<p>
                Vision Transformer(ViT)는 글을 위해 개발된 transformer encoder로 이미지를 분류한다(Dosovitskiy et al., 2020). 이미지를 patch로 자르고 이를 token의 sequence로 다룬다. Convolutional network는 이웃한 픽셀을 구조적으로 연결하지만, ViT는 어떤 patch가 서로 관련되는지를
                데이터에서 학습해야 한다. 이 페이지에서는 patch embedding을 유도하고, 모델이 이미지의 어떤 구조를 이용하지 않는지를 정확히 서술한 뒤, 세 가지 확장인 window attention, distillation, register token을 다룬다. 손글씨 숫자로 학습한 작은 ViT를{" "}
                <PageLink slug="cnn"/> 페이지의 CNN과 같은 학습 데이터에서 비교한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given an image <M x="x \in \mathbb{R}^{C \times H \times W}"/> with <M x="C"/> channels, the model returns the scores of <M x="K"/> classes. A transformer block, as derived on the page <PageLink slug="transformer"/>, maps a set of vectors to a set of
                vectors, and each head computes one score for every pair of them. If every pixel were a token, an image of <M x="224 \times 224"/> pixels would have 50,176 tokens and <M x="50{,}176^2 \approx 2.5 \cdot 10^9"/> scores per head and block. The image must
                therefore be reduced to fewer tokens before the first block, and the arrangement of the tokens in the plane must be given to the model, because attention does not depend on their order.
            </p>} ko={<p>
                Channel이 <M x="C"/>개인 이미지 <M x="x \in \mathbb{R}^{C \times H \times W}"/>가 주어지면 모델은 class <M x="K"/>개의 score를 출력한다. <PageLink slug="transformer"/> 페이지에서 유도한 transformer block은 벡터의 집합을 벡터의 집합으로 바꾸며, 각 head는
                벡터의 모든 쌍에 대해 score를 하나씩 계산한다. 픽셀마다 token을 두면 <M x="224 \times 224"/> 픽셀 이미지의 token은 50,176개이고, head와 block마다 score가 <M x="50{,}176^2 \approx 2.5 \cdot 10^9"/>개이다. 따라서 첫 block 이전에 token의 수를 줄여야 한다. 또
                attention은 token의 순서에 의존하지 않으므로, 평면에서의 배치를 모델에 따로 알려 주어야 한다.
            </p>}/>

            <h2>Patch Embedding</h2>
            <T en={<p>
                The image is divided into <M x="N = HW/P^2"/> square patches of <M x="P \times P"/> pixels. Every patch is flattened and mapped by one linear layer, shared by all patches, to a vector of dimension <M x="D"/>. A learned class token is placed in front:
            </p>} ko={<p>
                이미지를 <M x="P \times P"/> 픽셀인 정사각형 patch <M x="N = HW/P^2"/>개로 나눈다. 각 patch를 벡터로 펼치고, 모든 patch가 공유하는 linear layer 하나로 차원이 <M x="D"/>인 벡터에 대응시킨다. 맨 앞에는 학습되는 class token을 둔다.
            </p>}/>
            <Equation x="z^{(0)} = \big[\, x_{\text{cls}};\; W_p \operatorname{vec}(x_1) + b_p;\; \dots;\; W_p \operatorname{vec}(x_N) + b_p \,\big] + E" terms={[
                ["x_i", t("new term: patch i in reading order, an array of C × P × P values", "새로 추가된 항. 읽는 순서로 i번째인 patch. C × P × P개의 값")],
                ["\\operatorname{vec}", t("flattening into a vector", "벡터로 펼치는 연산")],
                ["W_p, b_p", t("new terms: patch projection, a D × CP² matrix, and its bias", "새로 추가된 항. Patch projection. D × CP² 행렬과 bias")],
                ["x_{\\text{cls}}", t("new term: learned class token, a vector of dimension D", "새로 추가된 항. 학습되는 class token. 차원이 D인 벡터")],
                ["E", t("learned position embeddings, one row for each of the N + 1 tokens", "학습되는 position embedding. Token N + 1개마다 한 행")],
                ["z^{(0)}", t("input of the first block, one row per token", "첫 block의 입력. Token마다 한 행")],
            ]}/>
            <Theorem title={t("patch projection as a convolution", "convolution으로 나타낸 patch projection")}>
                <T en={<p>
                    The vectors <M x="W_p \operatorname{vec}(x_i) + b_p"/> are the outputs of a convolutional layer with <M x="D"/> kernels of size <M x="P \times P"/>, stride <M x="P"/> and no padding, whose weights are the entries of <M x="W_p"/>:
                </p>} ko={<p>
                    벡터 <M x="W_p \operatorname{vec}(x_i) + b_p"/>는 크기가 <M x="P \times P"/>인 kernel <M x="D"/>개, stride <M x="P"/>, padding 0인 convolutional layer의 출력과 같다. 이 layer의 weight는 <M x="W_p"/>의 성분이다.
                </p>}/>
                <Equation x="\begin{gathered} y_d[r, s] = b_d + \sum_{c=1}^{C} \sum_{u=0}^{P-1} \sum_{v=0}^{P-1} w_{d,c}[u, v]\; x_c[Pr + u,\, Ps + v], \\ w_{d,c}[u, v] = (W_p)_{d,\; (c-1)P^2 + uP + v + 1} \end{gathered}" terms={[
                    ["y_d[r, s]", t("output d of the layer at the patch in row r and column s, counted from 0", "0부터 셀 때 r행 s열 patch에서 layer의 d번째 출력")],
                    ["w_{d,c}", t("kernel from channel c to output d", "channel c에서 출력 d로 가는 kernel")],
                    ["x_c", t("channel c of the image", "이미지의 channel c")],
                    ["b_d", t("component d of the bias", "bias의 d번째 성분")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The patch in row <M x="r"/> and column <M x="s"/> contains the pixels <M x="x_c[Pr + u, Ps + v]"/> with <M x="0 \le u, v < P"/>. Flattening in the order channel, row, column places this pixel at position <M x="(c-1)P^2 + uP + v + 1"/>, and the map
                    from <M x="(c, u, v)"/> to the position is one-to-one. The product <M x="(W_p \operatorname{vec}(x_i))_d"/> is therefore the triple sum above. By the definition of a convolutional layer, an output at <M x="(r, s)"/> with stride <M x="P"/> reads the
                    window that starts at <M x="(Pr, Ps)"/>, and the weights do not depend on <M x="(r, s)"/>. Both conditions hold. Since the stride equals the size of the kernel, the windows are disjoint and cover the image exactly once.
                </p>} ko={<p>
                    r행 s열의 patch는 <M x="0 \le u, v < P"/>인 픽셀 <M x="x_c[Pr + u, Ps + v]"/>로 이루어진다. Channel, 행, 열의 순서로 펼치면 이 픽셀은 <M x="(c-1)P^2 + uP + v + 1"/>번째에 놓이고, <M x="(c, u, v)"/>와 위치는 일대일로 대응한다. 따라서 곱{" "}
                    <M x="(W_p \operatorname{vec}(x_i))_d"/>는 위의 삼중 합이다. Convolutional layer의 정의에 따라 stride가 <M x="P"/>이면 <M x="(r, s)"/>의 출력은 <M x="(Pr, Ps)"/>에서 시작하는 window를 읽고, weight는 <M x="(r, s)"/>에 의존하지 않는다. 두 조건이 모두 성립한다.
                    Stride가 kernel의 크기와 같으므로 window는 서로 겹치지 않고 이미지를 정확히 한 번 덮는다.
                </p>}/>
            </Proof>
            <Example title={t("four patches of 2×2 pixels", "2×2 픽셀 patch 네 개")}>
                <T en={<p>For one channel, <M x="P = 2"/>, one output with the weights <M x="(1, -1, 0, 2)"/> and no bias, the layer computes</p>}
                   ko={<p>Channel이 하나이고 <M x="P = 2"/>이며, 출력 하나의 weight가 <M x="(1, -1, 0, 2)"/>이고 bias가 0이면 계산은 다음과 같다.</p>}/>
                <Equation x="\begin{pmatrix} 1 & 0 & 2 & 1 \\ 0 & 3 & 1 & 0 \\ 2 & 2 & 0 & 1 \\ 1 & 0 & 1 & 3 \end{pmatrix} \;\xrightarrow{\;w = \left(\begin{smallmatrix} 1 & -1 \\ 0 & 2 \end{smallmatrix}\right),\ \text{stride } 2\;}\; \begin{pmatrix} 7 & 1 \\ 0 & 5 \end{pmatrix}" terms={[
                    ["w", t("the weights arranged as a kernel", "kernel로 배열한 weight")],
                ]}/>
                <T en={<p>
                    The first patch is <M x="(1, 0, 0, 3)"/> and gives <M x="1 - 0 + 0 + 6 = 7"/>. The others are <M x="(2, 1, 1, 0)"/>, <M x="(2, 2, 1, 0)"/> and <M x="(0, 1, 1, 3)"/> with the values <M x="2 - 1 = 1"/>, <M x="2 - 2 = 0"/> and <M x="-1 + 6 = 5"/>.
                </p>} ko={<p>
                    첫 patch는 <M x="(1, 0, 0, 3)"/>이고 값은 <M x="1 - 0 + 0 + 6 = 7"/>이다. 나머지는 <M x="(2, 1, 1, 0)"/>, <M x="(2, 2, 1, 0)"/>, <M x="(0, 1, 1, 3)"/>이며 값은 각각 <M x="2 - 1 = 1"/>, <M x="2 - 2 = 0"/>, <M x="-1 + 6 = 5"/>이다.
                </p>}/>
            </Example>
            <T en={<p>
                ViT-B/16 uses <M x="P = 16"/> and <M x="D = 768"/>. For three channels and 224 pixels per side this gives <M x="N = 14^2 = 196"/> tokens, and <M x="CP^2 = 768"/> equals <M x="D"/>, so the projection does not reduce the dimension. If <M x="P"/> is halved,
                the number of tokens grows by a factor of 4 and the number of attention scores by 16, while small details remain in separate tokens.
            </p>} ko={<p>
                ViT-B/16은 <M x="P = 16"/>, <M x="D = 768"/>을 쓴다. Channel이 세 개이고 한 변이 224픽셀이면 token은 <M x="N = 14^2 = 196"/>개이고, <M x="CP^2 = 768"/>이 <M x="D"/>와 같으므로 projection이 차원을 줄이지 않는다. <M x="P"/>를 절반으로 줄이면 token의 수는
                4배, attention score의 수는 16배가 되지만 작은 세부 정보가 서로 다른 token에 남는다.
            </p>}/>

            <h2>{t("Encoder and Class Token", "Encoder와 class token")}</h2>
            <T en={<p>
                The sequence passes through <M x="L"/> pre-LN blocks. They differ from the blocks of a language model in one respect: attention has no mask, because all patches are given at the same time. The class scores are read from the final state of the class token:
            </p>} ko={<p>
                Sequence는 pre-LN block <M x="L"/>개를 지난다. Language model의 block과 다른 점은 하나이다. 모든 patch가 동시에 주어지므로 attention에 mask를 두지 않는다. Class score는 class token의 마지막 state에서 구한다.
            </p>}/>
            <Equation x="z^{(l)} = \operatorname{Block}_l\big(z^{(l-1)}\big), \quad l = 1, \dots, L, \qquad f(x) = V \operatorname{LN}\big(z^{(L)}_0\big) + c" terms={[
                ["z^{(l)}", t("states after block l, one row per token", "block l 이후의 state. Token마다 한 행")],
                ["z^{(L)}_0", t("final state of the class token", "class token의 마지막 state")],
                ["\\operatorname{LN}", t("layer normalization", "layer normalization")],
                ["V, c", t("weights and bias of the classifier", "classifier의 weight와 bias")],
                ["f(x)", t("scores of the K classes", "class K개의 score")],
            ]}/>
            <T en={<p>
                The class token contains no information about the image at the input. It collects this information by attention, so its weights show which patches each head reads. The mean of the final patch states can be used instead. Dosovitskiy et al. (2020) report that
                both choices work similarly well, but require different learning rates.
            </p>} ko={<p>
                입력에서 class token에는 이미지에 대한 정보가 없다. 이 정보는 attention을 통해 모이므로, class token의 attention weight는 각 head가 어떤 patch를 읽는지 보여 준다. Class token 대신 마지막 patch state의 평균을 쓸 수도 있다. Dosovitskiy et al.(2020)에 따르면 두 방법의
                성능은 비슷하지만 서로 다른 learning rate가 필요하다.
            </p>}/>

            <h2>{t("Position Embeddings", "Position embedding")}</h2>
            <T en={<p>
                Self-attention is equivariant to permutations of its input, as proved on the page <PageLink slug="transformer"/>. Without <M x="E"/>, the state of the class token would be the same for every arrangement of the patches. The rows of <M x="E"/> are learned
                separately and carry no built-in notion of a plane. In the experiments of Dosovitskiy et al. (2020), a ViT-B/16 without position embeddings reached 61.4% in a 5-shot evaluation on ImageNet, one with a learned vector per position 64.2%, and one
                with separate embeddings for the row and the column 64.0%. The model learns the arrangement itself: the embeddings of nearby patches become similar.
            </p>} ko={<p>
                <PageLink slug="transformer"/> 페이지에서 증명했듯이 self-attention은 입력의 permutation에 대해 equivariant하다. <M x="E"/>가 없으면 patch를 어떻게 배열해도 class token의 state가 같다. <M x="E"/>의 각 행은 따로 학습되며 평면에 대한 정보를 미리 담고 있지 않다.
                Dosovitskiy et al.(2020)의 실험에서 ImageNet 5-shot 평가의 정확도는 position embedding이 없는 ViT-B/16이 61.4%, 위치마다 벡터를 학습한 모델이 64.2%, 행과 열의 embedding을 따로 둔 모델이 64.0%였다. 배치는 모델이 스스로 학습하며, 가까운 patch의 embedding이 서로
                비슷해진다.
            </p>}/>
            <T en={<p>
                In the digit model of this page, the mean cosine similarity between two rows of <M x="E"/> is 0.53 for patches that share an edge, 0.27 for diagonal neighbors, and 0.03 for patches at a distance of 4 cells along a row or a column. Distance is not the only influence. For opposite corners of the image the value is 0.72, because the corners show only background in almost every image and the model has no reason to distinguish them.
            </p>} ko={<p>
                이 페이지의 숫자 모델에서 <M x="E"/>의 두 행 사이의 평균 cosine similarity는 변을 공유하는 patch에서 0.53, 대각선으로 이웃한 patch에서 0.27, 같은 행이나 열에서 4칸 떨어진 patch에서 0.03이다. 거리만 영향을 주는 것은 아니다. 이미지의 마주 보는 모서리에서는 이 값이 0.72이다. 모서리는 거의 모든 이미지에서 배경이므로 모델이 이들을 구별할 이유가 없다.
            </p>}/>
            <T en={<p>
                A change of the resolution at a fixed <M x="P"/> changes <M x="N"/>. The blocks accept any number of tokens, but <M x="E"/> has a fixed number of rows. The rows are therefore arranged as an image with <M x="D"/> channels and interpolated in two dimensions.
                Together with the patch projection, this is the only place at which the plane enters the original model by hand.
            </p>} ko={<p>
                <M x="P"/>를 고정하고 해상도를 바꾸면 <M x="N"/>이 바뀐다. Block은 token의 수에 관계없이 동작하지만 <M x="E"/>의 행의 수는 고정되어 있다. 그래서 행들을 channel이 <M x="D"/>개인 이미지로 배열하고 2차원으로 보간한다. 원래의 모델에서 평면의 구조를 사람이 직접 넣은 곳은
                patch projection과 이 보간뿐이다.
            </p>}/>

            <h2>Inductive Bias</h2>
            <T en={<p>
                The inductive bias of a model is the set of assumptions with which it generalizes beyond the training data. A convolutional layer assumes that nearby pixels are related and that a pattern has the same meaning everywhere. The next theorem shows that a ViT makes
                neither assumption about its patches: it cannot distinguish the true arrangement from any other.
            </p>} ko={<p>
                Inductive bias는 모델이 학습 데이터를 넘어 일반화할 때 사용하는 가정이다. Convolutional layer는 가까운 픽셀이 서로 관련되어 있고 같은 pattern이 어디에서나 같은 의미를 갖는다고 가정한다. 다음 정리는 ViT가 patch에 대해 어느 가정도 하지 않음을 보인다. ViT는 실제 배열과 다른
                배열을 구별하지 못한다.
            </p>}/>
            <Theorem title={t("no preferred arrangement of the patches", "patch 배열에 대한 대칭성")}>
                <T en={<p>
                    Let <M x="\pi"/> be a permutation of the <M x="N"/> patches, <M x="\pi x"/> the image whose patch <M x="i"/> is <M x="x_{\pi(i)}"/>, and <M x="\pi E"/> the position embeddings with <M x="(\pi E)_0 = E_0"/> and{" "}
                    <M x="(\pi E)_i = E_{\pi(i)}"/>. Then, for all weights and all images,
                </p>} ko={<p>
                    <M x="\pi"/>를 patch <M x="N"/>개의 permutation, <M x="\pi x"/>를 i번째 patch가 <M x="x_{\pi(i)}"/>인 이미지라 하고, position embedding <M x="\pi E"/>를 <M x="(\pi E)_0 = E_0"/>, <M x="(\pi E)_i = E_{\pi(i)}"/>로 정의하자. 그러면 모든 weight와 모든
                    이미지에 대해 다음이 성립한다.
                </p>}/>
                <Equation x="f(\pi x;\, \theta, \pi E) = f(x;\, \theta, E)" terms={[
                    ["\\theta", t("all weights except the position embeddings", "position embedding을 제외한 모든 weight")],
                    ["\\pi x, \\pi E", t("new terms: the rearranged image and the rearranged position embeddings", "새로 추가된 항. 재배열한 이미지와 position embedding")],
                ]}/>
                <T en={<p>
                    If the rows of <M x="E"/> are initialized independently from one distribution, a ViT that is trained and tested on images rearranged by a fixed <M x="\pi"/> has the same distribution of test accuracies as a ViT trained and tested on the original images.
                </p>} ko={<p>
                    <M x="E"/>의 행을 하나의 분포에서 독립적으로 초기화하면, 고정된 <M x="\pi"/>로 재배열한 이미지에서 학습하고 시험한 ViT의 정확도는 원래 이미지에서 학습하고 시험한 ViT의 정확도와 같은 분포를 따른다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<><p>
                    Row <M x="i \ge 1"/> of the input of the first block is <M x="W_p \operatorname{vec}(x_{\pi(i)}) + b_p + E_{\pi(i)}"/>, which is row <M x="\pi(i)"/> of the original input. Row 0 is unchanged. The input is thus permuted, and each block permutes its output
                    in the same way, because attention without a mask is permutation equivariant and the other layers act on each row separately. Row 0 remains in place, so <M x="z^{(L)}_0"/> and the scores are equal.
                </p><p>
                    For the second statement, start the first training at <M x="(\theta, \pi E)"/> with rearranged images and the second at <M x="(\theta, E)"/> with the original ones, using the same batches. By the first statement both losses agree as functions of the weights,
                    if the rows of <M x="E"/> are renamed by <M x="\pi"/>. The gradients therefore agree up to this renaming. The update rules of gradient descent and AdamW treat all rows alike, so the relation remains valid after every step, and both models give the same
                    predictions. Since the rows are independent and identically distributed, <M x="\pi E"/> has the same distribution as <M x="E"/>, which proves the claim.
                </p></>} ko={<><p>
                    첫 block의 입력에서 <M x="i \ge 1"/>인 행은 <M x="W_p \operatorname{vec}(x_{\pi(i)}) + b_p + E_{\pi(i)}"/>이고, 이는 원래 입력의 <M x="\pi(i)"/>번째 행이다. 0번째 행은 그대로이다. 즉 입력의 행이 재배열된 것이다. Mask가 없는 attention은 permutation
                    equivariant하고 나머지 layer는 행마다 따로 작용하므로, 각 block의 출력도 같은 방식으로 재배열된다. 0번째 행은 제자리에 있으므로 <M x="z^{(L)}_0"/>과 score가 같다.
                </p><p>
                    둘째 결론을 보이기 위해, 첫째 학습은 재배열한 이미지와 <M x="(\theta, \pi E)"/>에서, 둘째 학습은 원래 이미지와 <M x="(\theta, E)"/>에서 시작하고 같은 batch를 쓴다고 하자. 첫째 결론에 따라 <M x="E"/>의 행의 이름을 <M x="\pi"/>로 바꾸면 두 loss는 weight의 함수로서
                    같다. 따라서 gradient도 이 대응에 따라 같다. Gradient descent와 AdamW의 update 규칙은 모든 행을 똑같이 다루므로 이 관계는 매 step 이후에도 유지되고, 두 모델의 예측은 같다. 행들이 독립이고 같은 분포를 따르므로 <M x="\pi E"/>와 <M x="E"/>의 분포는 같다. 이로써
                    결론을 얻는다.
                </p></>}/>
            </Proof>
            <T en={<p>
                The statement does not hold for a CNN, whose kernels combine pixels of adjacent patches. Table 1 tests both models. One random permutation of the 49 patches was drawn for each run and applied to all training and test images.
            </p>} ko={<p>
                CNN의 kernel은 이웃한 patch의 픽셀을 결합하므로 CNN에서는 이 명제가 성립하지 않는다. 표 1은 두 모델을 시험한 결과이다. 실행마다 patch 49개의 무작위 permutation을 하나 뽑아 모든 학습 이미지와 시험 이미지에 적용했다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Test accuracy after training on 5,000 digits, mean and range of three runs (%)", "표 1. 숫자 이미지 5,000장으로 학습한 뒤의 시험 정확도. 세 번 실행한 결과의 평균과 범위(%)")}</caption>
                <thead><tr><th/><th>{t("original images", "원래 이미지")}</th><th>{t("patches rearranged", "patch를 재배열한 이미지")}</th></tr></thead>
                <tbody>
                    <tr><th>CNN</th><td>98.4 (98.3, 98.5)</td><td>96.4 (96.3, 96.4)</td></tr>
                    <tr><th>ViT</th><td>97.8 (97.8, 98.0)</td><td>97.8 (97.6, 98.0)</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The rearrangement costs the CNN 2.0 percentage points. The means of the ViT differ by less than 0.1 points, which is within the range of the three runs, as the theorem predicts. With rearranged patches the ViT is the better model, because the assumption of
                the CNN about neighboring pixels is wrong at the borders of the patches.
            </p>} ko={<p>
                재배열하면 CNN의 정확도는 2.0%p 낮아진다. ViT의 두 평균은 0.1%p 미만으로 차이가 나며, 이는 세 번 실행한 결과의 범위 안에 있어 정리의 예측과 일치한다. Patch를 재배열한 이미지에서는 ViT의 정확도가 더 높다. 이웃한 픽셀에 대한 CNN의 가정이 patch의 경계에서 맞지 않기
                때문이다.
            </p>}/>
            <T en={<p>
                The difference concerns the assumptions and not the functions that attention can represent. With scores that depend on the relative position, a single attention layer contains every convolution (Cordonnier et al., 2020).
            </p>} ko={<p>
                차이는 가정에 있으며, attention이 나타낼 수 있는 함수의 범위에 있지 않다. Score가 상대 위치에 의존하면 attention layer 하나로 모든 convolution을 나타낼 수 있다(Cordonnier et al., 2020).
            </p>}/>
            <Theorem title={t("attention can express a convolution", "attention에 의한 convolution의 표현")}>
                <T en={<p>
                    Consider <M x="K^2"/> heads, one for each offset <M x="\Delta_h"/> of a <M x="K \times K"/> kernel, and let the score of a token at position <M x="q"/> for a token at position <M x="k"/> be the quadratic function below. For{" "}
                    <M x="\alpha \to \infty"/>, the layer computes the convolution with the matrices <M x="A_h"/> at every position whose window lies inside the image:
                </p>} ko={<p>
                    <M x="K \times K"/> kernel의 offset <M x="\Delta_h"/>마다 head를 하나씩 두어 head가 <M x="K^2"/>개라고 하자. 위치 <M x="q"/>의 token이 위치 <M x="k"/>의 token에 주는 score를 아래의 이차 함수로 정한다. <M x="\alpha \to \infty"/>이면, window가
                    이미지 안에 있는 모든 위치에서 이 layer는 행렬 <M x="A_h"/>에 의한 convolution을 계산한다.
                </p>}/>
                <Equation x="s_h(q, k) = -\alpha\, \lVert k - q - \Delta_h \rVert^2, \qquad \sum_{h=1}^{K^2} A_h \sum_k \frac{e^{s_h(q,k)}}{\sum_{k'} e^{s_h(q,k')}}\, x_k \;\longrightarrow\; \sum_{h=1}^{K^2} A_h\, x_{q + \Delta_h}" terms={[
                    ["s_h(q, k)", t("score of head h, a function of the relative position", "head h의 score. 상대 위치의 함수")],
                    ["\\Delta_h", t("new term: offset assigned to head h, for K = 3 one of (−1, −1), …, (1, 1)", "새로 추가된 항. Head h에 배정한 offset. K = 3이면 (−1, −1), …, (1, 1) 중 하나")],
                    ["\\alpha", t("new term: sharpness of the scores", "새로 추가된 항. Score의 뾰족한 정도")],
                    ["A_h", t("product of the output and value matrices of head h", "head h의 output 행렬과 value 행렬의 곱")],
                    ["x_k", t("vector of the token at position k", "위치 k에 있는 token의 벡터")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    For fixed <M x="q"/> and <M x="h"/>, the score is 0 at <M x="k = q + \Delta_h"/> and at most <M x="-\alpha"/> at every other position of the grid, since the squared distance of two different grid points is at least 1. With <M x="N"/> tokens, the softmax
                    weight of all other positions together is at most <M x="(N - 1)\, e^{-\alpha}"/>, which tends to 0. Head <M x="h"/> thus returns <M x="x_{q + \Delta_h}"/>, and the output matrix adds the terms <M x="A_h x_{q + \Delta_h}"/>. A convolution with the
                    kernel matrix <M x="A_h"/> at offset <M x="\Delta_h"/> is this sum. The matrix <M x="A_h"/> is arbitrary if the dimension of a head is at least the smaller of the input and output dimensions.
                </p>} ko={<p>
                    <M x="q"/>와 <M x="h"/>를 고정하면 score는 <M x="k = q + \Delta_h"/>에서 0이다. 서로 다른 격자점 사이의 거리의 제곱은 1 이상이므로 격자의 다른 모든 위치에서 score는 <M x="-\alpha"/> 이하이다. Token이 <M x="N"/>개이면 나머지 위치의 softmax weight의 합은{" "}
                    <M x="(N - 1)\, e^{-\alpha}"/> 이하이고 0으로 수렴한다. 따라서 head <M x="h"/>의 출력은 <M x="x_{q + \Delta_h}"/>이고, output 행렬이 <M x="A_h x_{q + \Delta_h}"/>를 모두 더한다. Offset <M x="\Delta_h"/>에서 kernel 행렬이 <M x="A_h"/>인
                    convolution이 바로 이 합이다. Head의 차원이 입력 차원과 출력 차원 중 작은 값 이상이면 <M x="A_h"/>는 임의의 행렬이 될 수 있다.
                </p>}/>
            </Proof>
            <T en={<p>
                A ViT can therefore learn locality, but it needs data to do so. Dosovitskiy et al. (2020) measured the effect of the amount of data. Pretrained on ImageNet alone, the large ViT-L/16 reached 76.5% on ImageNet, less than the smaller ViT-B/16 with
                77.9%, and both were below ResNets of comparable size. After pretraining on 300 million images, ViT-L/16 reached 87.1% and exceeded them.
            </p>} ko={<p>
                즉 ViT는 locality를 학습할 수 있지만 그만큼 데이터가 필요하다. Dosovitskiy et al.(2020)은 데이터의 양이 미치는 영향을 측정했다. ImageNet만으로 pretraining하면 큰 모델인 ViT-L/16의 ImageNet 정확도는 76.5%로 더 작은 ViT-B/16의 77.9%보다 낮았고, 둘 다 비슷한 크기의
                ResNet에 미치지 못했다. 이미지 3억 장으로 pretraining하면 ViT-L/16은 87.1%에 도달하여 ResNet을 앞섰다.
            </p>}/>

            <h2>Window Attention</h2>
            <T en={<p>
                Detection and segmentation need small patches and large images, for which the quadratic cost of attention is prohibitive. The Swin Transformer (Liu et al., 2021) restricts attention to windows of <M x="M \times M"/> tokens that do not overlap.
            </p>} ko={<p>
                Detection과 segmentation에는 작은 patch와 큰 이미지가 필요하고, 이때 token 수의 제곱에 비례하는 attention의 비용은 감당하기 어렵다. Swin Transformer(Liu et al., 2021)는 attention을 서로 겹치지 않는 <M x="M \times M"/> token window 안으로 제한한다.
            </p>}/>
            <Theorem title={t("cost of global and window attention", "global attention과 window attention의 비용")}>
                <T en={<p>For <M x="n"/> tokens of dimension <M x="D"/>, the numbers of multiplications of one attention layer, without the softmax, are</p>}
                   ko={<p>차원이 <M x="D"/>인 token <M x="n"/>개에 대해, softmax를 제외한 attention layer 하나의 곱셈 횟수는 다음과 같다.</p>}/>
                <Equation x="\Omega_{\text{global}} = 4nD^2 + 2n^2 D, \qquad \Omega_{\text{window}} = 4nD^2 + 2M^2 n D" terms={[
                    ["n", t("number of tokens", "token의 수")],
                    ["D", t("dimension of a token", "token의 차원")],
                    ["M", t("new term: side of a window in tokens", "새로 추가된 항. Window 한 변의 token 수")],
                    ["\\Omega", t("number of multiplications", "곱셈 횟수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    The projections to queries, keys and values and the output projection each multiply an <M x="n \times D"/> matrix by a <M x="D \times D"/> matrix, which takes <M x="4nD^2"/> multiplications. One head of dimension <M x="D/H"/> computes{" "}
                    <M x="n^2"/> scores with <M x="D/H"/> multiplications each, and the weighted sums of the values take the same number. Over <M x="H"/> heads the two steps need <M x="2n^2 D"/>. With windows, there are <M x="n/M^2"/> groups of <M x="M^2"/> tokens. Replacing{" "}
                    <M x="n"/> by <M x="M^2"/> in the second term and multiplying by the number of groups gives <M x="(n/M^2) \cdot 2M^4 D = 2M^2 nD"/>. The projections act on each token separately and are unchanged.
                </p>} ko={<p>
                    Query, key, value로의 projection과 output projection은 각각 <M x="n \times D"/> 행렬과 <M x="D \times D"/> 행렬의 곱이므로 곱셈이 모두 <M x="4nD^2"/>번 필요하다. 차원이 <M x="D/H"/>인 head 하나는 score <M x="n^2"/>개를 각각 곱셈{" "}
                    <M x="D/H"/>번으로 계산하고, value의 weighted sum에도 같은 횟수가 든다. Head <M x="H"/>개에서 두 단계의 합은 <M x="2n^2 D"/>이다. Window를 쓰면 token <M x="M^2"/>개로 된 그룹이 <M x="n/M^2"/>개 있다. 둘째 항에서 <M x="n"/>을 <M x="M^2"/>으로 바꾸고 그룹의 수를
                    곱하면 <M x="(n/M^2) \cdot 2M^4 D = 2M^2 nD"/>가 된다. Projection은 token마다 따로 작용하므로 그대로이다.
                </p>}/>
            </Proof>
            <T en={<p>
                For a fixed <M x="M"/> the cost is linear in the number of tokens. The ratio of both costs is <M x="(2D + n)/(2D + M^2)"/>. Table 2 evaluates the formulas for the first stage of Swin-T, which has patches of <M x="4 \times 4"/> pixels,{" "}
                <M x="D = 96"/> and <M x="M = 7"/>.
            </p>} ko={<p>
                <M x="M"/>이 고정되어 있으면 비용은 token의 수에 비례한다. 두 비용의 비는 <M x="(2D + n)/(2D + M^2)"/>이다. 표 2는 Swin-T의 첫 단계에 대해 위 식을 계산한 것이다. Patch는 <M x="4 \times 4"/> 픽셀이고 <M x="D = 96"/>, <M x="M = 7"/>이다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Multiplications of one attention layer in billions", "표 2. Attention layer 하나의 곱셈 횟수(10억 번)")}</caption>
                <thead><tr><th>{t("side of the image (pixels)", "이미지 한 변(픽셀)")}</th><th>{t("tokens", "token 수")}</th><th>global</th><th>window</th><th>{t("ratio", "비")}</th></tr></thead>
                <tbody>
                    {[224, 448, 896].map((side) => {
                        const tokens = (side / 4) ** 2
                        const sum = ([a, b]: [number, number]) => a + b
                        const [all, part] = [sum(attentionCost(tokens, WIDTH)), sum(attentionCost(tokens, WIDTH, WINDOW))]
                        return <tr key={side}><th>{side}</th><td>{tokens.toLocaleString("en")}</td><td>{billions(all)}</td><td>{billions(part)}</td><td>{(all / part).toFixed(1)}</td></tr>
                    })}
                </tbody>
            </table>
            <T en={<p>
                With fixed windows, two tokens on opposite sides of a window border would never interact. Swin therefore alternates two partitions. In every second block the borders are shifted by <M x="\lfloor M/2 \rfloor"/> tokens in both directions, so a new window
                contains tokens from up to four old ones. The shifted partition has incomplete windows at the edge of the image. The implementation shifts the tokens cyclically instead, which keeps the number and the size of the windows, and a mask blocks attention between tokens
                that are not neighbors in the image. On ImageNet the shift improved Swin-T from 80.2% to 81.3%, and on COCO detection from 47.7 to 50.5 box AP (Liu et al., 2021).
            </p>} ko={<p>
                Window가 고정되어 있으면 window 경계의 양쪽에 있는 두 token은 서로 영향을 주지 못한다. 그래서 Swin은 두 가지 분할을 번갈아 쓴다. 두 block마다 한 번씩 경계를 가로와 세로로 <M x="\lfloor M/2 \rfloor"/> token만큼 옮기면, 새 window에 이전 window 최대 네 개의 token이
                들어간다. 옮긴 분할에서는 이미지 가장자리에 불완전한 window가 생긴다. 구현에서는 대신 token을 순환 이동하여 window의 수와 크기를 유지하고, 이미지에서 이웃하지 않은 token 사이의 attention을 mask로 막는다. 이 이동으로 Swin-T의 ImageNet 정확도는 80.2%에서 81.3%로, COCO
                detection의 box AP는 47.7에서 50.5로 높아졌다(Liu et al., 2021).
            </p>}/>
            <T en={<p>
                Two further choices bring back properties of a CNN. A learned bias that depends only on the relative position is added to every score within a window. Offsets range from <M x="-(M-1)"/> to <M x="M-1"/> along each axis, so a head needs{" "}
                <M x="(2M-1)^2 = 169"/> values for <M x="M = 7"/>. Between the stages, patch merging concatenates <M x="2 \times 2"/> neighboring tokens and projects them from <M x="4D"/> to <M x="2D"/> dimensions. For 224 pixels the maps have 56, 28, 14 and 7 tokens per
                side, the same resolutions as in a ResNet, and the detection and segmentation heads of the pages <PageLink slug="object-detection"/> and <PageLink slug="segmentation"/> can be attached.
            </p>} ko={<p>
                다른 두 가지 설계는 CNN의 성질을 되살린다. 첫째, window 안의 모든 score에 상대 위치에만 의존하는 학습 bias를 더한다. Offset은 축마다 <M x="-(M-1)"/> 이상 <M x="M-1"/> 이하이므로 <M x="M = 7"/>일 때 head마다 <M x="(2M-1)^2 = 169"/>개의 값이 필요하다. 둘째, 단계
                사이에서 patch merging이 이웃한 <M x="2 \times 2"/>개의 token을 이어 붙이고 차원을 <M x="4D"/>에서 <M x="2D"/>로 projection한다. 한 변이 224픽셀이면 map의 한 변은 56, 28, 14, 7 token으로 ResNet의 해상도와 같다. 따라서{" "}
                <PageLink slug="object-detection"/> 페이지와 <PageLink slug="segmentation"/> 페이지의 출력 구조를 그대로 연결할 수 있다.
            </p>}/>

            <h2>Distillation</h2>
            <T en={<p>
                A teacher with a suitable inductive bias can replace part of the missing data. DeiT (Touvron et al., 2020) adds a second learned token, the distillation token, with its own classifier. The class token is trained on the true label and the distillation token on
                the most probable class of the teacher:
            </p>} ko={<p>
                적절한 inductive bias를 가진 teacher는 부족한 데이터의 일부를 대신할 수 있다. DeiT(Touvron et al., 2020)는 학습되는 둘째 token인 distillation token과 이를 위한 classifier를 추가한다. Class token은 실제 label로, distillation token은 teacher가 가장 확률이 높다고 판단한
                class로 학습한다.
            </p>}/>
            <Equation x="\mathcal{L} = -\tfrac12 \log p_{\text{cls}}(y \mid x) - \tfrac12 \log p_{\text{dist}}(y_t \mid x), \qquad y_t = \operatorname*{arg\,max}_k\, g(x)_k" terms={[
                ["p_{\\text{cls}}", t("softmax of the classifier on the class token", "class token에 대한 classifier의 softmax")],
                ["p_{\\text{dist}}", t("new term: softmax of the classifier on the distillation token", "새로 추가된 항. Distillation token에 대한 classifier의 softmax")],
                ["y", t("true label", "실제 label")],
                ["g(x), y_t", t("new terms: scores of the teacher and its predicted class", "새로 추가된 항. Teacher의 score와 예측 class")],
            ]}/>
            <T en={<p>
                At test time the two softmax outputs are added. If both terms used the same classifier, the loss would be the cross-entropy with the target <M x="(e_y + e_{y_t})/2"/>, where <M x="e_k"/> is the one-hot vector of class <M x="k"/>. For an augmented image on
                which the teacher contradicts the label, one classifier would have to compromise. Two tokens avoid this. The older form of distillation (Hinton et al., 2015) compares the full distributions at a temperature{" "}
                <M x="\tau"/>. DeiT found the hard labels better, and it found convolutional teachers better than transformers of similar accuracy. The authors attribute this to the inductive bias that the student receives through the labels. With distillation,
                DeiT-B improved from 81.8% to 83.4% on ImageNet, without any other images.
            </p>} ko={<p>
                시험할 때에는 두 softmax 출력을 더한다. 두 항이 같은 classifier를 쓴다면 loss는 target이 <M x="(e_y + e_{y_t})/2"/>인 cross-entropy가 된다. 여기서 <M x="e_k"/>는 class <M x="k"/>의 one-hot 벡터이다. 변형한 이미지에서 teacher의 예측이 label과 다르면 classifier 하나로는 두
                target을 절충해야 하지만, token을 둘로 나누면 그럴 필요가 없다. 이전의 distillation(Hinton et al., 2015)은 temperature <M x="\tau"/>에서 분포 전체를 비교한다. DeiT의 실험에서는 hard label이 더 나았고, 정확도가 비슷한 transformer보다 convolutional network가 더 좋은 teacher였다.
                저자들은 student가 label을 통해 inductive bias를 전달받기 때문이라고 설명한다. 다른 이미지를 추가하지 않고도 distillation으로 DeiT-B의 ImageNet 정확도가 81.8%에서 83.4%로 높아졌다.
            </p>}/>

            <h2>Registers</h2>
            <T en={<p>
                In large ViTs, a few patch tokens take over a second role. Darcet et al. (2023) found that about 2% of the output tokens of DINOv2 have a norm roughly ten times as large as the others. Such tokens appear mostly in uniform areas, whose content is
                already contained in the neighboring patches. A linear classifier recovers the position and the pixels of their patch less accurately than for ordinary tokens, but the class of the image more accurately. The model has thus replaced local information by global information,
                and the maps of its features contain outliers that disturb dense prediction.
            </p>} ko={<p>
                큰 ViT에서는 일부 patch token이 다른 역할을 맡는다. Darcet et al.(2023)에 따르면 DINOv2의 출력 token 중 약 2%의 norm이 나머지보다 10배 정도 크다. 이런 token은 주로 균일한 영역에 나타나며, 그 내용은 이웃한 patch에 이미 들어 있다. Linear classifier로 예측해 보면 patch의
                위치와 픽셀은 일반 token보다 덜 정확하게, 이미지의 class는 더 정확하게 나온다. 모델이 국소 정보를 이미지 전체의 정보로 바꾸어 저장한 것이며, 그 결과 feature map에 dense prediction을 방해하는 outlier가 생긴다.
            </p>}/>
            <T en={<p>
                Registers give this information a place of its own. <M x="R"/> further learned tokens are added to the sequence and discarded after the last block:
            </p>} ko={<p>
                Register는 이 정보를 저장할 별도의 자리이다. 학습되는 token <M x="R"/>개를 sequence에 추가하고 마지막 block 이후에 버린다.
            </p>}/>
            <Equation x="z^{(0)} = [\, x_{\text{cls}} + E_0;\; r_1;\; \dots;\; r_R;\; e_1 + E_1;\; \dots;\; e_N + E_N \,], \qquad e_i = W_p \operatorname{vec}(x_i) + b_p" terms={[
                ["r_j", t("new term: register j, a learned vector of dimension D", "새로 추가된 항. Register j. 차원이 D인 학습 벡터")],
                ["R", t("number of registers, 4 in most experiments", "register의 수. 대부분의 실험에서 4")],
                ["e_i, E_i", t("projection and position embedding of patch i", "patch i의 projection과 position embedding")],
                ["x_{\\text{cls}}", t("class token", "class token")],
            ]}/>
            <T en={<p>
                With registers the outliers disappear from the patch tokens. The number of scores grows by the factor <M x="((N + 1 + R)/(N + 1))^2"/>, for <M x="N = 196"/> and <M x="R = 4"/> by 4%, and the complete computation by less than 2%. The authors did
                not find outliers in small models. The digit model of this page has no registers.
            </p>} ko={<p>
                Register를 두면 patch token에서 outlier가 사라진다. Score의 수는 <M x="((N + 1 + R)/(N + 1))^2"/>배로 늘어나 <M x="N = 196"/>, <M x="R = 4"/>에서 4% 증가하고, 전체 계산량의 증가는 2% 미만이다. 저자들은 작은 모델에서는 outlier를 발견하지 못했다. 이 페이지의 숫자 모델에는
                register가 없다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                The model has patches of <M x="4 \times 4"/> pixels, <M x="N = 49"/>, <M x="D = 64"/>, three blocks with four heads and 154,314 parameters. It was trained on the 60,000 training images of MNIST for 7,500 steps of 64 images and reaches 98.9% on the 10,000 test
                images. The CNN has 9,098 parameters. If the patches are rearranged together with the position embeddings, the output of the ViT is unchanged, as stated by the theorem. If only the patches are rearranged, both models receive images unlike those of their training.
            </p>} ko={<p>
                모델의 patch는 <M x="4 \times 4"/> 픽셀이고 <M x="N = 49"/>, <M x="D = 64"/>이다. Head가 네 개인 block 세 개로 이루어지며 파라미터는 154,314개이다. MNIST의 학습 이미지 60,000장으로 이미지 64장씩 7,500 step 학습했고, 시험 이미지 10,000장에서 정확도는 98.9%이다. CNN의 파라미터는
                9,098개이다. Patch와 position embedding을 함께 재배열하면 정리에서 보인 대로 ViT의 출력이 변하지 않는다. Patch만 재배열하면 두 모델 모두 학습할 때와 다른 이미지를 받게 된다.
            </p>}/>
            <VitLab/>

            <h2>{t("Results: Amount of Training Data", "실험 결과: 학습 데이터의 양")}</h2>
            <T en={<p>
                Both models were trained on the same random subsets of MNIST, with the same number of steps (3,750 steps of 64 images), the same optimizer (AdamW with a cosine schedule) and the same augmentation, a shift by up to two pixels. The learning rate of each model
                was chosen on 5,000 further training images. The third row adds a distillation token, whose teacher is the CNN trained on the same labeled images.
            </p>} ko={<p>
                두 모델을 MNIST에서 무작위로 고른 같은 부분 집합으로 학습했다. Step 수(이미지 64장씩 3,750 step), optimizer(AdamW와 cosine schedule), 최대 두 픽셀을 이동하는 augmentation도 같다. Learning rate는 학습에 쓰지 않은 학습 이미지 5,000장으로 모델마다 정했다. 셋째 행은 distillation
                token을 추가한 것이며, teacher는 label이 있는 같은 이미지로 학습한 CNN이다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Test accuracy by the number of training images, mean and range of three runs (%)", "표 3. 학습 이미지의 수에 따른 시험 정확도. 세 번 실행한 결과의 평균과 범위(%)")}</caption>
                <thead><tr><th/><th>300</th><th>1,000</th><th>5,000</th><th>60,000</th></tr></thead>
                <tbody>
                    <tr><th>{t("CNN (9,098 parameters)", "CNN(파라미터 9,098개)")}</th><td>94.9 (94.6, 95.2)</td><td>97.3 (97.1, 97.6)</td><td>98.4 (98.3, 98.5)</td><td>98.9 (98.9, 98.9)</td></tr>
                    <tr><th>{t("ViT (154,314 parameters)", "ViT(파라미터 154,314개)")}</th><td>91.0 (90.5, 92.0)</td><td>96.1 (96.1, 96.2)</td><td>97.8 (97.8, 98.0)</td><td>98.4 (98.3, 98.5)</td></tr>
                    <tr><th>{t("ViT, distilled from the CNN", "CNN으로 distillation한 ViT")}</th><td>-</td><td>96.1 (95.9, 96.3)</td><td>-</td><td>-</td></tr>
                </tbody>
            </table>
            <T en={<p>
                The CNN is better in every column, although it has 17 times fewer parameters. The difference is 3.9 percentage points with 300 images, 1.2 with 1,000, and 0.5 with 5,000 and with all images. An inductive bias that fits the data is worth most when data is scarce.
                In the last column every image is used only four times on average, so the number of steps limits the accuracy as well: the ViT of the demo, trained for twice as many steps, reached 98.9%. Distillation had no effect here. For one of the three teachers the
                predictions were compared with the labels on all 25 shifts of its 1,000 training images, and they agreed in every case. The second token therefore received the same targets as the class token. In DeiT the teacher was trained on ImageNet, whose stronger
                augmentation often changes what an image shows, so the prediction of the teacher adds information to the label.
            </p>} ko={<p>
                CNN은 파라미터가 17배 적지만 모든 열에서 정확도가 더 높다. 차이는 이미지 300장에서 3.9%p, 1,000장에서 1.2%p, 5,000장과 전체에서 0.5%p이다. 데이터에 맞는 inductive bias는 데이터가 적을 때 가장 큰 도움이 된다. 마지막 열에서는 이미지 한 장을 평균 네 번만 사용하므로 step 수도
                정확도를 제한한다. 두 배의 step으로 학습한 데모의 ViT는 98.9%에 도달했다. Distillation은 이 실험에서 효과가 없었다. Teacher 세 개 중 하나의 예측을 학습 이미지 1,000장의 이동 25가지 모두에서 label과 비교했더니 항상 일치했다. 즉 둘째 token의 target은 class token의 target과 같았다.
                DeiT의 teacher는 ImageNet으로 학습했고, 더 강한 augmentation은 이미지에 보이는 내용을 자주 바꾸므로 teacher의 예측이 label에 없는 정보를 더한다.
            </p>}/>

            <Algorithm code={`def vision_transformer(x):
    for i in 1 .. N:
        e[i] ← W_p vec(patch i of x) + b_p          # 1
    z ← [x_cls; e[1]; ...; e[N]] + E                 # 2
    for l in 1 .. L:
        z ← z + attention(LN(z))                     # 3
        z ← z + mlp(LN(z))
    return V LN(z[0]) + c                            # 4`} steps={[
                {en: <>One matrix product for all patches, or a convolution with stride <M x="P"/>. The cost is <M x="HWCD"/> multiplications.</>,
                    ko: <>모든 patch에 대한 행렬 곱 한 번 또는 stride가 <M x="P"/>인 convolution이다. 곱셈은 <M x="HWCD"/>번 필요하다.</>},
                {en: <>If the resolution differs from training, the rows of <M x="E"/> for the patches are first interpolated on the new grid. The row of the class token is kept.</>,
                    ko: <>해상도가 학습할 때와 다르면 patch에 해당하는 <M x="E"/>의 행을 먼저 새 격자로 보간한다. Class token의 행은 그대로 둔다.</>},
                {en: <>Attention has no mask. With windows, the tokens are divided into groups before the scores are computed.</>,
                    ko: <>Attention에 mask가 없다. Window를 쓰면 score를 계산하기 전에 token을 그룹으로 나눈다.</>},
                {en: <>Only the class token is read for classification. Dense prediction uses the rows <M x="z[1], \dots, z[N]"/> as a map with <M x="D"/> channels.</>,
                    ko: <>분류에서는 class token만 읽는다. Dense prediction에서는 행 <M x="z[1], \dots, z[N]"/>을 channel이 <M x="D"/>개인 map으로 쓴다.</>},
            ]}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Resolution.</strong> Objects smaller than a patch share one token with their surroundings. A smaller patch raises the cost of global attention with the fourth power of <M x="1/P"/>.</li>
                <li><strong>Shifted images.</strong> A shift by a multiple of <M x="P"/> moves the patches to other positions, but the position embeddings stay in place. Any other shift also changes the content of every patch. The model is therefore not translation equivariant and learns
                    robustness to shifts from augmented data.</li>
                <li><strong>Attention maps as explanations.</strong> A weight describes how much one token reads another in one head. The values, the other heads and the residual connection also determine the output, so a large weight does not prove that a patch is
                    the reason for a prediction.</li>
                <li><strong>Scope of the experiment.</strong> MNIST images are small, centered and without background. The comparison shows the effect of the training data for two small models and does not rank the architectures. The parameter counts differ by a factor
                    of 17, and the results on natural images above are quoted from the cited papers.</li>
            </ul>} ko={<ul>
                <li><strong>해상도.</strong> Patch보다 작은 물체는 주변과 하나의 token을 공유한다. Patch를 줄이면 global attention의 비용은 <M x="1/P"/>의 네제곱에 비례하여 증가한다.</li>
                <li><strong>이동한 이미지.</strong> 이미지를 <M x="P"/>의 배수만큼 이동하면 patch가 다른 위치로 옮겨지지만 position embedding은 제자리에 있다. 그 밖의 이동에서는 모든 patch의 내용도 바뀐다. 따라서 모델은 translation equivariant하지 않으며, 이동에 대한 robustness를
                    augmentation한 데이터에서 학습한다.</li>
                <li><strong>설명으로서의 attention map.</strong> Weight는 한 head에서 token 하나가 다른 token을 얼마나 읽는지를 나타낸다. 출력은 value, 다른 head, residual connection에도 의존하므로, weight가 크다고 해서 그 patch가 예측의 근거라고 할 수는 없다.</li>
                <li><strong>실험의 범위.</strong> MNIST 이미지는 작고 가운데에 맞추어져 있으며 배경이 없다. 이 비교는 작은 두 모델에서 학습 데이터의 영향을 보여 줄 뿐이며 architecture의 우열을 뜻하지 않는다. 두 모델의 파라미터 수는 17배 차이가 난다. 위에 적은 자연 이미지의 결과는
                    인용한 논문의 값이다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/vision/vit.py", code: python}, {path: "python/ai/vision/train_vit.py", code: training},
                {path: "document/src/engine/vit.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>G. Hinton, O. Vinyals, J. Dean, <a href="https://arxiv.org/abs/1503.02531">Distilling the Knowledge in a Neural Network</a>, 2015.</li>
                <li>J.-B. Cordonnier, A. Loukas, M. Jaggi, <a href="https://arxiv.org/abs/1911.03584">On the Relationship between Self-Attention and Convolutional Layers</a>, ICLR, 2020.</li>
                <li>A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, et al., <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, ICLR, 2021.</li>
                <li>H. Touvron, M. Cord, M. Douze, F. Massa, A. Sablayrolles, H. Jégou, <a href="https://arxiv.org/abs/2012.12877">Training Data-Efficient Image Transformers &amp; Distillation through Attention</a>, ICML, 2021.</li>
                <li>Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, et al., <a href="https://arxiv.org/abs/2103.14030">Swin Transformer: Hierarchical Vision Transformer using Shifted Windows</a>, ICCV, 2021.</li>
                <li>T. Darcet, M. Oquab, J. Mairal, P. Bojanowski, <a href="https://arxiv.org/abs/2309.16588">Vision Transformers Need Registers</a>, ICLR, 2024.</li>
            </ul>
        </>
    )
}

export default VisionTransformer
