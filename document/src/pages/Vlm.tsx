import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import VlmLab from "../views/VlmLab"
import clip from "../../../python/ai/multimodal/clip.py?raw"
import vlm from "../../../python/ai/multimodal/vlm.py?raw"
import typescript from "../engine/vlm.ts?raw"

const Vlm = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A vision-language model (VLM) answers questions about images in text. Most current models combine two parts that are
                trained separately: an image encoder that was pretrained to align images with text, and a language model. This page
                builds both parts on small synthetic scenes for which every answer can be checked. CLIP aligns images and captions,
                and a decoder that reads the image tokens of the frozen encoder describes scenes and answers questions about them.
            </p>} ko={<p>
                VLM(vision-language model)은 이미지에 대한 질문에 글로 답한다. 현재 모델 대부분은 따로 학습한 두 부분을 결합한다. 하나는 이미지와 글을 align하도록
                pretraining한 image encoder이고, 다른 하나는 language model이다. 이 페이지에서는 모든 답을 확인할 수 있는 작은 합성 장면으로 두 부분을 만든다.
                CLIP이 이미지와 caption을 align하고, frozen encoder의 image token을 읽는 decoder가 장면을 설명하고 질문에 답한다.
            </p>}/>
            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given an image <M x="I"/> and a question <M x="\ell"/>, the model returns a distribution over answers{" "}
                <M x="y = (y_1, \dots, y_m)"/> and generates them word by word, as the language model of the previous page. The new difficulty is the
                input. An image is an array of numbers without a vocabulary, and image-question-answer triples are far scarcer than text or
                than images with captions. This determines the usual procedure. An image encoder is first trained on image-caption pairs, a small
                module then maps its output to the input space of a language model, and only the last step uses questions and answers. Classification
                networks such as the CNN of the first page are not sufficient here, because they assign one of a fixed list of labels.
            </p>} ko={<p>
                이미지 <M x="I"/>와 질문 <M x="\ell"/>이 주어졌을 때 모델은 답 <M x="y = (y_1, \dots, y_m)"/>의 분포를 출력하고, 앞 페이지의 language model처럼 한 단어씩
                생성한다. 새로운 어려움은 입력에 있다. 이미지는 vocabulary가 없는 수의 배열이고, 이미지와 질문과 답이 모두 있는 데이터는 글이나 caption이 붙은 이미지보다 훨씬 적다. 일반적인
                학습 절차는 이 조건에서 정해진다. 먼저 이미지와 caption의 쌍으로 image encoder를 학습하고, 작은 module로 그 출력을 language model의 입력 공간에 대응시키며, 질문과 답은 마지막
                단계에서만 쓴다. 첫 페이지의 CNN과 같은 분류 모델은 정해진 label 목록에서 하나를 고르므로 이 문제에 충분하지 않다.
            </p>}/>
            <T en={<p>
                A scene is a 32×32 image divided into four cells. Each cell is empty or holds one of four shapes in one of four colours, with a
                small random offset, size and noise during training. Captions and answers follow from the scene, for example “a red circle at
                the top left and a blue square at the bottom right”. Training uses scenes of one to three objects.
            </p>} ko={<p>
                장면은 네 칸으로 나뉜 32×32 이미지이다. 각 칸은 비어 있거나, 네 가지 색 중 하나로 칠한 네 가지 도형 중 하나를 담는다. 학습 중에는 위치, 크기, noise를 조금씩
                무작위로 바꾼다. Caption과 답은 장면에서 정해진다. 예를 들면 “a red circle at the top left and a blue square at the bottom
                right”이다. 학습에는 물체가 1~3개인 장면을 쓴다.
            </p>}/>

            <h2>Vision Transformer</h2>
            <T en={<p>
                The Vision Transformer (ViT) treats an image as a sequence (Dosovitskiy et al., 2020). It cuts the image into patches, maps each
                patch linearly to a vector, and prepends a learned class token:
            </p>} ko={<p>
                Vision Transformer(ViT)는 이미지를 sequence로 다룬다(Dosovitskiy et al., 2020). 이미지를 patch로 자르고, 각 patch를 선형 변환으로
                벡터에 대응시킨 뒤, 학습되는 class token을 맨 앞에 붙인다.
            </p>}/>
            <Equation x="z^{(0)} = \big[\, x_{\text{cls}};\; W_p\, \operatorname{vec}(P_1) + b_p;\; \dots;\; W_p\, \operatorname{vec}(P_{16}) + b_p \,\big] + E_{\text{pos}}" terms={[
                ["P_i", t("new term: the i-th patch of 8×8 pixels in raster order, with three colour channels", "새로 추가된 항. raster order로 i번째인 8×8 픽셀 patch. 색 채널은 세 개")],
                ["\\operatorname{vec}", t("flattening into a vector of 192 numbers", "192개의 수로 펼친 벡터")],
                ["W_p, b_p", t("patch projection to width 64", "width 64로의 patch projection")],
                ["x_{\\text{cls}}", t("new term: learned class token whose final state summarises the image", "새로 추가된 항. 학습되는 class token. 최종 상태가 이미지를 요약한다")],
                ["E_{\\text{pos}}", t("learned position embeddings for the 17 positions", "17개 위치의 학습되는 position embedding")],
            ]}/>
            <T en={<p>
                The sequence then passes through the same pre-LN blocks as on the transformer page, except that attention is not
                masked, since every patch may attend to every other one. The image encoder here has three blocks of width 64 and
                166,912 parameters.
            </p>} ko={<p>
                이후 sequence는 transformer 페이지와 같은 pre-LN block을 지난다. 다만 모든 patch가 다른 모든 patch를 참조할 수 있으므로 attention에
                mask를 두지 않는다. 여기서 image encoder는 width가 64인 block 세 개로 이루어지며 파라미터는 166,912개이다.
            </p>}/>

            <T en={<p>
                For an image of <M x="H \times W"/> pixels and patches of <M x="P \times P"/> pixels the number of patches
                is <M x="N = HW/P^2"/>. Here <M x="32 \cdot 32 / 8^2 = 16"/>, and each patch has <M x="8 \cdot 8 \cdot 3 = 192"/> numbers. A smaller patch
                preserves finer detail in separate tokens. Halving <M x="P"/> multiplies the number of tokens by 4 and the number of attention scores
                by 16. The patch projection is identical to a convolution with kernel size and stride <M x="P"/>. Apart from it, the
                model contains no locality. A CNN connects neighbouring pixels by construction, whereas the ViT must learn from data which patches are
                neighbours, through <M x="E_{\text{pos}}"/>. Dosovitskiy et al. (2020) found that ViTs trained on ImageNet alone are inferior to
                ResNets of comparable size and reach or exceed them after pretraining on 14 to 300 million images. When the resolution changes, they
                keep the patch size and interpolate the position embeddings in two dimensions.
            </p>} ko={<p>
                <M x="H \times W"/> 픽셀 이미지를 <M x="P \times P"/> 픽셀 patch로 나누면 patch의 수는 <M x="N = HW/P^2"/>이다.
                여기서는 <M x="32 \cdot 32 / 8^2 = 16"/>이고, patch 하나는 <M x="8 \cdot 8 \cdot 3 = 192"/>개의 수이다. Patch가 작을수록 세부 정보가 서로 다른 token에
                남는다. <M x="P"/>를 절반으로 줄이면 token의 수는 4배, attention score의 수는 16배가 된다. Patch projection은 kernel 크기와 stride가 <M x="P"/>인
                convolution과 같다. 이를 제외하면 모델에 locality가 없다. CNN은 이웃한 픽셀을 구조적으로 연결하지만, ViT는 어느 patch가 서로 이웃인지를{" "}
                <M x="E_{\text{pos}}"/>를 통해 데이터에서 학습해야 한다. Dosovitskiy et al.(2020)에 따르면 ViT는 ImageNet만으로 학습하면 비슷한 크기의 ResNet보다 못하지만,
                이미지 1,400만~3억 장으로 pretraining하면 ResNet과 같거나 더 낫다. 해상도가 바뀌면 patch 크기는 그대로 두고 position embedding을 2차원으로 보간한다.
            </p>}/>

            <h2>{t("Contrastive Pretraining (CLIP)", "Contrastive pretraining(CLIP)")}</h2>
            <T en={<p>
                CLIP trains an image encoder and a text encoder together so that an image and its caption map to nearby unit vectors
                (Radford et al., 2021). For a batch of <M x="B"/> pairs, the model must identify the caption of each image among
                the <M x="B"/> captions and the image of each caption among the <M x="B"/> images. The loss is the symmetric InfoNCE
                objective (van den Oord et al., 2018):
            </p>} ko={<p>
                CLIP은 image encoder와 text encoder를 함께 학습하여, 이미지와 그 caption이 가까운 단위 벡터에 대응하게 한다(Radford et al., 2021).{" "}
                <M x="B"/>개의 쌍으로 이루어진 batch에서, 각 이미지에 맞는 caption을 <M x="B"/>개의 caption 중에서 고르고 각 caption에 맞는
                이미지를 <M x="B"/>개의 이미지 중에서 고르도록 학습한다. Loss는 대칭 InfoNCE 목적 함수이다(van den Oord et al., 2018).
            </p>}/>
            <Equation x="\mathcal{L} = -\frac{1}{2B} \sum_{i=1}^{B} \left[ \log \frac{e^{s\, u_i^{\top} v_i}}{\sum_{j} e^{s\, u_i^{\top} v_j}} + \log \frac{e^{s\, u_i^{\top} v_i}}{\sum_{j} e^{s\, u_j^{\top} v_i}} \right]" terms={[
                ["u_i", t("new term: unit embedding of image i, the projected class token", "새로 추가된 항. 이미지 i의 단위 embedding. class token을 projection한 것")],
                ["v_j", t("new term: unit embedding of caption j, the projected state of its end token", "새로 추가된 항. caption j의 단위 embedding. end token의 상태를 projection한 것")],
                ["\\mathcal{L}", t("contrastive loss of the batch", "batch의 contrastive loss")],
                ["s", t("learned inverse temperature, 32.4 after training", "학습되는 inverse temperature. 학습 후 32.4")],
                ["B", t("batch size, 256", "batch size. 256")],
            ]}/>
            <T en={<p>
                The first term is the cross-entropy of a classification among <M x="B"/> captions with the scores{" "}
                <M x="S_{ij} = s\, u_i^{\top} v_j"/>, whose correct class is <M x="j = i"/>. The second is the same with images and captions exchanged. The
                other pairs of the batch, called negatives, prevent the trivial solution in which all embeddings are equal. In that case every
                probability is <M x="1/B"/> and the loss is <M x="\log B"/>, 5.55 for <M x="B = 256"/>. The gradient shows how the pairs interact.
            </p>} ko={<p>
                첫째 항은 score <M x="S_{ij} = s\, u_i^{\top} v_j"/>로 <M x="B"/>개의 caption 중 하나를 고르는 분류의 cross-entropy이고, 정답은 <M x="j = i"/>이다. 둘째
                항은 이미지와 caption을 맞바꾼 것이다. Batch의 나머지 쌍을 negative라 하며, 이들이 모든 embedding이 같아지는 자명한 해를 막는다. 모든 embedding이 같으면 확률은 모두{" "}
                <M x="1/B"/>이고 loss는 <M x="\log B"/>, 즉 <M x="B = 256"/>에서 5.55이다. 쌍들이 서로 어떻게 작용하는지는 gradient에 나타난다.
            </p>}/>
            <Theorem title={t("gradient of the contrastive loss", "contrastive loss의 gradient")}>
                <T en={<p>Let <M x="p"/> be the softmax of <M x="S"/> over each row and <M x="q"/> the softmax over each column. Then</p>}
                   ko={<p><M x="S"/>의 행별 softmax를 <M x="p"/>, 열별 softmax를 <M x="q"/>라 하면 다음이 성립한다.</p>}/>
                <Equation x="\frac{\partial \mathcal{L}}{\partial S_{ij}} = \frac{p_{ij} + q_{ij} - 2\,[i = j]}{2B} =: G_{ij}, \qquad \frac{\partial \mathcal{L}}{\partial u_i} = s \sum_{j} G_{ij}\, v_j, \qquad \frac{\partial \mathcal{L}}{\partial s} = \sum_{i,j} G_{ij}\, u_i^{\top} v_j" terms={[
                    ["S_{ij}", t("score of image i and caption j", "이미지 i와 caption j의 score")],
                    ["p_{ij}", t("probability of caption j for image i", "이미지 i에 대한 caption j의 확률")],
                    ["q_{ij}", t("probability of image i for caption j", "caption j에 대한 이미지 i의 확률")],
                    ["G_{ij}", t("new term: gradient with respect to the score", "새로 추가된 항. score에 대한 gradient")],
                    ["[i = j]", t("1 for a matching pair, otherwise 0", "맞는 쌍이면 1, 아니면 0")],
                    ["u_i, v_j, s, B", t("embeddings, inverse temperature and batch size", "embedding, inverse temperature, batch size")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    For row <M x="i"/>, <M x="-\log p_{ii} = -S_{ii} + \log \sum_k e^{S_{ik}}"/>. The derivative of the first term with respect
                    to <M x="S_{ij}"/> is <M x="-[i = j]"/>, and that of the second is <M x="e^{S_{ij}} / \sum_k e^{S_{ik}} = p_{ij}"/>. The other rows do not
                    contain <M x="S_{ij}"/>. The columns give <M x="q_{ij} - [i = j]"/> in the same way, and the factor <M x="1/(2B)"/> of the loss gives{" "}
                    <M x="G_{ij}"/>. The remaining two formulas follow from the chain rule with{" "}
                    <M x="\partial S_{ij}/\partial u_i = s\, v_j"/> and <M x="\partial S_{ij}/\partial s = u_i^{\top} v_j"/>. The normalisation of the
                    embeddings adds one further step, which removes the component of the gradient along <M x="u_i"/>.
                </p>} ko={<p>
                    행 <M x="i"/>에서 <M x="-\log p_{ii} = -S_{ii} + \log \sum_k e^{S_{ik}}"/>이다. 첫째 항을 <M x="S_{ij}"/>로 미분하면{" "}
                    <M x="-[i = j]"/>이고, 둘째 항을 미분하면 <M x="e^{S_{ij}} / \sum_k e^{S_{ik}} = p_{ij}"/>이다. 다른 행에는 <M x="S_{ij}"/>가 없다. 열에서도 같은
                    방식으로 <M x="q_{ij} - [i = j]"/>를 얻고, loss의 계수 <M x="1/(2B)"/>를 곱하면 <M x="G_{ij}"/>가 된다. 나머지 두 식은{" "}
                    <M x="\partial S_{ij}/\partial u_i = s\, v_j"/>와 <M x="\partial S_{ij}/\partial s = u_i^{\top} v_j"/>에 chain rule을 적용한 것이다. Embedding의
                    normalization까지 미분하면 gradient에서 <M x="u_i"/> 방향의 성분이 제거된다.
                </p>}/>
            </Proof>
            <T en={<p>
                A gradient step moves <M x="u_i"/> toward its own caption, with weight <M x="2 - p_{ii} - q_{ii}"/>, and away from the other captions in
                proportion to <M x="p_{ij} + q_{ij}"/>. Captions that are already dissimilar have almost no influence, and the most similar wrong caption,
                called a hard negative, dominates. The inverse temperature controls this concentration. If two captions differ in cosine similarity
                by <M x="\delta"/>, their probabilities differ by the factor <M x="e^{s\delta}"/>. For <M x="\delta = 0.1"/> this is 1.1
                at <M x="s = 1"/> and 25 at <M x="s = 32.4"/>. A large <M x="s"/> is necessary because cosine similarities are limited to{" "}
                <M x="[-1, 1]"/>. With <M x="s = 1"/> and <M x="B = 256"/>, even a similarity of 1 for the correct pair and −1 for all others gives a loss
                of <M x="\log(1 + 255\, e^{-2}) = 3.57"/> per row. Radford et al. initialise <M x="s"/> at <M x="1/0.07 = 14.3"/>, learn it in the form{" "}
                <M x="s = e^{a}"/> and limit it to 100 for stability.
            </p>} ko={<p>
                Gradient step은 <M x="u_i"/>를 weight <M x="2 - p_{ii} - q_{ii}"/>로 자신의 caption 쪽으로 옮기고, <M x="p_{ij} + q_{ij}"/>에 비례하여 다른 caption에서
                멀어지게 한다. 이미 similarity가 낮은 caption은 거의 영향을 주지 않으며, 틀린 caption 중 similarity가 가장 높은 것이 gradient를 좌우한다. 이를 hard negative라 한다. 이
                집중의 정도는 inverse temperature가 정한다. 두 caption의 cosine similarity가 <M x="\delta"/>만큼 다르면 확률은{" "}
                <M x="e^{s\delta}"/>배 다르다. <M x="\delta = 0.1"/>일 때 이 값은 <M x="s = 1"/>에서 1.1, <M x="s = 32.4"/>에서 25이다. Cosine similarity의 범위가{" "}
                <M x="[-1, 1]"/>로 제한되므로 <M x="s"/>는 커야 한다. <M x="s = 1"/>, <M x="B = 256"/>이면 맞는 쌍의 similarity가 1이고 나머지가 모두 −1이어도 행마다
                loss가 <M x="\log(1 + 255\, e^{-2}) = 3.57"/>이다. Radford et al.은 <M x="s"/>를 <M x="1/0.07 = 14.3"/>으로 초기화하고{" "}
                <M x="s = e^{a}"/>의 형태로 학습하며, 안정성을 위해 100 이하로 제한한다.
            </p>}/>
            <Example title={t("a batch of three pairs", "쌍 세 개로 이루어진 batch")}>
                <T en={<p>Let <M x="s = 10"/> and let the cosine similarities (rows: images, columns: captions) be the matrix <M x="C"/>. Then</p>}
                   ko={<p><M x="s = 10"/>이고 cosine similarity가 행렬 <M x="C"/>와 같다고 하자. 행은 이미지, 열은 caption이다. 그러면 다음과 같다.</p>}/>
                <Equation x="\begin{gathered} C = \begin{pmatrix} 0.8 & 0.6 & 0.1 \\ 0.5 & 0.7 & 0.2 \\ 0.1 & 0.3 & 0.9 \end{pmatrix}, \\[6pt] p = \begin{pmatrix} 0.880 & 0.119 & 0.001 \\ 0.118 & 0.876 & 0.006 \\ 0.000 & 0.002 & 0.997 \end{pmatrix}, \quad q = \begin{pmatrix} 0.952 & 0.265 & 0.000 \\ 0.047 & 0.721 & 0.001 \\ 0.001 & 0.013 & 0.999 \end{pmatrix} \end{gathered}" terms={[
                    ["C", t("cosine similarities of images and captions", "이미지와 caption의 cosine similarity")],
                    ["p", t("softmax of sC over each row", "sC의 행별 softmax")],
                    ["q", t("softmax of sC over each column", "sC의 열별 softmax")],
                ]}/>
                <T en={<p>
                    For the first row, <M x="p_{11} = 1/(1 + e^{-2} + e^{-7}) = 0.880"/>. The six terms of the loss are 0.128, 0.133, 0.003 for the
                    images and 0.050, 0.327, 0.001 for the captions, and <M x="\mathcal{L}"/> is their mean, 0.107. The largest term belongs to the second
                    caption, which is almost as similar to image 1 (0.6) as to its own image (0.7). Accordingly,{" "}
                    <M x="G_{12} = (0.119 + 0.265)/6 = 0.064"/> is the largest gradient of a wrong pair, whereas <M x="G_{13} = 0.0002"/>. The derivative with
                    respect to <M x="s"/> is −0.017, so the loss decreases if <M x="s"/> grows.
                </p>} ko={<p>
                    첫 행에서 <M x="p_{11} = 1/(1 + e^{-2} + e^{-7}) = 0.880"/>이다. Loss의 여섯 항은 이미지에서 0.128, 0.133, 0.003, caption에서 0.050, 0.327, 0.001이고,{" "}
                    <M x="\mathcal{L}"/>은 그 평균인 0.107이다. 가장 큰 항은 둘째 caption의 것이다. 이 caption은 자신의 이미지(0.7)와 거의 같은 정도로 이미지 1과도 비슷하다(0.6).
                    따라서 틀린 쌍의 gradient 중 <M x="G_{12} = (0.119 + 0.265)/6 = 0.064"/>가 가장 크고, <M x="G_{13}"/>은 0.0002에 불과하다. <M x="s"/>에 대한 미분은
                    −0.017이므로 <M x="s"/>가 커지면 loss가 줄어든다.
                </p>}/>
            </Example>
            <T en={<p>
                The text encoder of this page is a causal transformer of two blocks (108,480 parameters) that reads the caption followed by an end
                token. In this dataset two scenes can share a caption, so pairs with identical captions are both counted as correct in the targets.
            </p>} ko={<p>
                이 페이지의 text encoder는 block 두 개로 이루어진 causal transformer(파라미터 108,480개)이며, caption 뒤에 end token을 붙여 읽는다. 이 데이터에서는 두 장면의
                caption이 같을 수 있으므로, caption이 같은 쌍은 target에서 모두 정답으로 센다.
            </p>}/>

            <h3>Zero-shot classification</h3>
            <T en={<p>
                After training, any set of captions acts as a classifier. For classes <M x="c = 1, \dots, K"/>, each class name is written as a
                caption, its embedding <M x="v_c"/> is computed once, and the image is assigned to the class with the highest score:
            </p>} ko={<p>
                학습이 끝나면 어떤 caption 집합이든 classifier로 쓸 수 있다. Class <M x="c = 1, \dots, K"/>의 이름을 각각 caption으로 쓰고 embedding{" "}
                <M x="v_c"/>를 한 번 계산해 둔 뒤, 이미지를 score가 가장 높은 class로 분류한다.
            </p>}/>
            <Equation x="P(c \mid I) = \frac{e^{s\, u(I)^{\top} v_c}}{\sum_{k=1}^{K} e^{s\, u(I)^{\top} v_k}}, \qquad \hat c = \arg\max_c\; u(I)^{\top} v_c" terms={[
                ["u(I)", t("unit embedding of the image", "이미지의 단위 embedding")],
                ["v_c", t("new term: unit embedding of the caption for class c", "새로 추가된 항. class c의 caption에 대한 단위 embedding")],
                ["s", t("inverse temperature", "inverse temperature")],
                ["K", t("number of classes", "class의 수")],
                ["\\hat c", t("predicted class", "예측한 class")],
            ]}/>
            <T en={<p>
                This is a linear classifier whose weight vectors are produced by the text encoder instead of being trained on labelled images. No
                example of the classes is needed, which is called zero-shot classification. The wording matters, because the text encoder was trained on
                captions and not on single words. On ImageNet, Radford et al. gained 1.3 percentage points with the template “A photo of a {"{label}"}.”
                and 3.5 more by averaging the embeddings of 80 templates, and reached 76.2% top-1 accuracy.
            </p>} ko={<p>
                이는 weight 벡터를 label이 있는 이미지로 학습하는 대신 text encoder로 만든 linear classifier이다. Class의 예시가 하나도 필요하지 않으므로 zero-shot
                classification이라 한다. Text encoder는 단어 하나가 아니라 caption으로 학습했으므로 표현 방식이 결과에 영향을 준다. Radford et al.은 ImageNet에서 “A photo of a{" "}
                {"{label}"}.”라는 template으로 1.3%p, template 80개의 embedding을 평균하여 추가로 3.5%p를 높였고, top-1 accuracy 76.2%를 얻었다.
            </p>}/>

            <h3>Sigmoid loss</h3>
            <T en={<p>
                The softmax couples all pairs of the batch. Its denominators require the complete <M x="B \times B"/> score matrix, which is costly when a
                batch is distributed over many devices. SigLIP treats every pair as a separate binary classification (Zhai et al., 2023):
            </p>} ko={<p>
                Softmax는 batch의 모든 쌍을 서로 연결한다. 분모를 계산하려면 <M x="B \times B"/> score 행렬 전체가 필요하며, batch가 여러 장치에 나뉘어 있으면 비용이 크다. SigLIP은
                모든 쌍을 각각 독립적인 이진 분류로 다룬다(Zhai et al., 2023).
            </p>}/>
            <Equation x="\mathcal{L}_{\text{sig}} = -\frac{1}{B} \sum_{i=1}^{B} \sum_{j=1}^{B} \log \sigma\big( y_{ij} (s\, u_i^{\top} v_j + b) \big), \qquad y_{ij} = \begin{cases} 1 & i = j \\ -1 & i \ne j \end{cases}" terms={[
                ["\\sigma", t("logistic function", "logistic 함수")],
                ["y_{ij}", t("new term: label of the pair", "새로 추가된 항. 쌍의 label")],
                ["b", t("new term: learned bias", "새로 추가된 항. 학습되는 bias")],
                ["u_i, v_j", t("unit embeddings of image i and caption j", "이미지 i와 caption j의 단위 embedding")],
                ["s, B", t("inverse temperature and batch size", "inverse temperature와 batch size")],
            ]}/>
            <T en={<p>
                The gradient with respect to a score is <M x="(\sigma(s\,u_i^{\top}v_j + b) - [i=j])/B"/> and depends on this pair alone. The bias is needed
                because a batch contains <M x="B - 1"/> negatives for each positive. At the start of training the similarities are close to zero.
                With <M x="b = 0"/> and <M x="B = 256"/>, the negatives contribute <M x="255 \log 2 = 177"/> to the loss per image and the positive only
                0.69, so the first steps only lower all scores. With <M x="b = -10"/>, the value used by the authors with <M x="s = 10"/>, the negatives
                contribute 0.012 and the positive 10. For the matrix <M x="C"/> above with <M x="s = 10"/> and <M x="b = -10"/>, the three positive
                pairs contribute 2.127, 3.049 and 1.313, the six negative pairs 0.026 together, and the loss is 2.172.
            </p>} ko={<p>
                Score에 대한 gradient는 <M x="(\sigma(s\,u_i^{\top}v_j + b) - [i=j])/B"/>이며 해당 쌍에만 의존한다. Batch에는 positive 하나마다 negative가{" "}
                <M x="B - 1"/>개 있으므로 bias가 필요하다. 학습 초기에는 similarity가 0에 가깝다. <M x="b = 0"/>, <M x="B = 256"/>이면 이미지마다 negative가 loss에{" "}
                <M x="255 \log 2 = 177"/>을, positive는 0.69만을 더하므로 처음 몇 step은 모든 score를 낮추는 데 쓰인다. 저자들이 <M x="s = 10"/>과 함께 쓴 값인{" "}
                <M x="b = -10"/>이면 negative가 0.012, positive가 10을 더한다. 위의 행렬 <M x="C"/>에 <M x="s = 10"/>, <M x="b = -10"/>을 적용하면 positive 쌍 세 개가
                2.127, 3.049, 1.313, negative 쌍 여섯 개가 합쳐서 0.026을 더하며 loss는 2.172이다.
            </p>}/>

            <h2>{t("Demo: CLIP", "Demo: CLIP")}</h2>
            <T en={<p>
                Edit the scene below. The candidate captions use the same words as the true caption in a different composition:
                colours or shapes exchanged between the first two objects, or the objects moved to each other's cells.
            </p>} ko={<p>
                아래에서 장면을 바꿀 수 있다. 후보 caption은 정답과 같은 단어를 쓰지만 composition이 다르다. 처음 두 물체의 색이나 도형을 서로 바꾸거나, 두 물체의 칸을 맞바꾼 것이다.
            </p>}/>
            <VlmLab part="clip"/>

            <h2>{t("Results: Compositional Understanding", "결과: Compositional understanding")}</h2>
            <T en={<p>
                CLIP was trained for 4,000 steps on 60,000 rendered scenes. Large CLIP models often fail to distinguish a caption
                from one that composes the same words differently, and Yuksekgonul et al. (2023) attribute this to the retrieval
                objective. Retrieval in web data rarely requires word order, so a model that treats captions as bags of words can
                still reach a low loss. To test this mechanism, a second model was trained on batches in which no two captions
                contain the same multiset of words, so that no batch contains a hard negative that differs from the positive only in
                composition. Table 1 reports both models on 300 new scenes of two objects with different colours and shapes.
            </p>} ko={<p>
                CLIP은 렌더링한 장면 60,000개로 4,000 step 학습했다. 큰 CLIP 모델은 같은 단어를 다르게 조합한 caption을 구별하지 못하는 경우가 많다. Yuksekgonul
                et al.(2023)은 그 원인을 retrieval 목적 함수에서 찾는다. 웹 데이터의 retrieval에서는 단어 순서가 필요한 경우가 드물어서, caption을 bag of
                words로 다루는 모델도 loss를 낮출 수 있다는 것이다. 이 가설을 확인하기 위해 두 번째 모델은 같은 단어 multiset을 가진 caption이 한 batch에 두 번 들어가지
                않게 학습했다. 이 경우 composition만 다른 hard negative가 학습 중에 한 번도 나오지 않는다. 표 1은 색과 도형이 서로 다른 두 물체로 이루어진 새 장면
                300개에서 두 모델을 비교한 것이다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Fraction of scenes in which the true caption scores above the hard negative", "표 1. 정답 caption의 score가 hard negative보다 높은 장면의 비율")}</caption>
                <thead><tr><th>{t("training batches", "학습 batch")}</th><th>{t("colours swapped", "색 교환")}</th><th>{t("shapes swapped", "도형 교환")}</th><th>{t("cells swapped", "칸 교환")}</th><th>{t("retrieval top-1 of 100", "100개 중 top-1 retrieval")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("random", "무작위")}</th><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td></tr>
                    <tr><th>{t("no hard negatives", "hard negative 없음")}</th><td>1.000</td><td>0.997</td><td>1.000</td><td>1.000</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Both models distinguish the compositions, so removing hard negatives does not by itself produce the failure here. In
                this dataset every caption appears as the positive of its own image, and the images of swapped scenes differ, so the
                text encoder must give the two captions different embeddings even if they never occur in the same batch. The failure
                of large models therefore depends on properties of web data that this experiment does not reproduce, such as captions
                that mention only some objects.
            </p>} ko={<p>
                두 모델 모두 composition을 올바르게 구별하므로, 이 데이터에서는 hard negative를 빼는 것만으로는 실패가 생기지 않는다. 모든 caption이 해당 이미지의
                positive로 나오고, 교환한 장면의 이미지는 서로 다르다. 따라서 두 caption이 같은 batch에 함께 나오지 않더라도 text encoder는 둘에 다른 embedding을
                주어야 한다. 즉 큰 모델의 실패는 이 실험이 재현하지 않는 웹 데이터의 성질에서 비롯된다. 예를 들어 실제 caption은 이미지에 있는 물체 중 일부만 언급한다.
            </p>}/>

            <h2>{t("Connecting a Language Model", "Language model 연결")}</h2>
            <T en={<p>
                A single embedding per image suffices for retrieval but not for generating answers. LLaVA keeps the patch outputs of
                a frozen CLIP image encoder, maps them with a small projector into the word embedding space of a language model, and
                places them in front of the text (Liu et al., 2023). The model on this page follows this design with a two-layer
                projector, as in LLaVA-1.5:
            </p>} ko={<p>
                이미지당 embedding 하나는 retrieval에는 충분하지만 답을 생성하기에는 부족하다. LLaVA는 frozen CLIP image encoder의 patch 출력을 작은
                projector로 language model의 word embedding space에 대응시켜 글 앞에 놓는다(Liu et al., 2023). 이 페이지의 모델도 이 구조를 따르며,
                LLaVA-1.5처럼 two-layer projector를 쓴다.
            </p>}/>
            <Equation x="h_i = W_2 \operatorname{ReLU}\!\big( W_1 \operatorname{LN}(z_i^{(L)}) + b_1 \big) + b_2, \qquad \text{input} = [\, h_1, \dots, h_{16},\; e(w_1), \dots, e(w_m),\; e(?) \,]" terms={[
                ["z_i^{(L)}", t("state of patch i after the last block of the frozen image encoder", "frozen image encoder의 마지막 block 이후 patch i의 상태")],
                ["\\operatorname{LN}", t("final layer normalisation of the image encoder", "image encoder의 마지막 layer normalization")],
                ["W_1, b_1, W_2, b_2", t("new term: projector from width 64 to the decoder width 96 (15,552 parameters)", "새로 추가된 항. width 64를 decoder의 width 96으로 바꾸는 projector(파라미터 15,552개)")],
                ["h_i", t("new term: image token i", "새로 추가된 항. i번째 image token")],
                ["e(w)", t("token embedding of word w; w_1 … w_m is the question", "단어 w의 token embedding. w_1 … w_m은 질문")],
            ]}/>
            <T en={<p>
                A causal decoder of three blocks reads this sequence and generates the answer word by word until it emits an end token. Only the
                answer tokens enter the loss, and the image encoder is not updated. The image tokens are ordinary positions of the sequence, so every
                word can attend to every patch in every block.
            </p>} ko={<p>
                Block 세 개로 이루어진 causal decoder가 이 sequence를 읽고, end token을 생성할 때까지 답을 한 단어씩 생성한다. Loss에는 답의 token만 들어가고
                image encoder는 갱신하지 않는다. Image token은 sequence의 보통 위치와 같으므로, 모든 block에서 모든 단어가 모든 patch를 참조할 수 있다.
            </p>}/>
            <T en={<p>Two other designs are common:</p>} ko={<p>널리 쓰이는 다른 구조는 두 가지이다.</p>}/>
            <T en={<ul>
                <li><strong>Cross-attention.</strong> Flamingo keeps the language model frozen and inserts new layers whose queries come from the text
                    and whose keys and values come from the image (Alayrac et al., 2022). The output of such a layer is multiplied
                    by <M x="\tanh(\alpha)"/> with a learned scalar <M x="\alpha"/> that starts at 0, so training starts exactly at the original
                    language model.</li>
                <li><strong>Resampler.</strong> A small transformer with <M x="m"/> learned queries reads the <M x="N"/> patch vectors by cross-attention and
                    returns <M x="m"/> vectors, independent of the resolution. Flamingo uses 64 such vectors, and the Q-Former of BLIP-2 uses 32
                    (J. Li et al., 2023). What the queries do not extract is lost to the language model.</li>
            </ul>} ko={<ul>
                <li><strong>Cross-attention.</strong> Flamingo는 language model을 고정하고, query는 글에서, key와 value는 이미지에서 오는 새 layer를 그 사이에 넣는다(Alayrac
                    et al., 2022). 이 layer의 출력에는 0에서 시작하는 학습 scalar <M x="\alpha"/>의 <M x="\tanh(\alpha)"/>를 곱한다. 따라서 학습은 정확히 원래의 language
                    model에서 시작한다.</li>
                <li><strong>Resampler.</strong> 학습되는 query <M x="m"/>개를 가진 작은 transformer가 cross-attention으로 patch 벡터 <M x="N"/>개를 읽고, 해상도와 무관하게
                    벡터 <M x="m"/>개를 출력한다. Flamingo는 64개, BLIP-2의 Q-Former는 32개를 쓴다(J. Li et al., 2023). Query가 추출하지 않은 정보는 language model에 전달되지
                    않는다.</li>
            </ul>}/>
            <table>
                <caption>{t("Table 2. Ways to connect N patch vectors to a language model that reads T text tokens", "표 2. Patch 벡터 N개를 text token T개를 읽는 language model에 연결하는 방법")}</caption>
                <thead><tr><th/><th>{t("length of the sequence", "sequence의 길이")}</th><th>{t("scores per layer", "layer당 score")}</th><th>{t("change to the language model", "language model의 변경")}</th></tr></thead>
                <tbody>
                    <tr><th>Projector (LLaVA)</th><td><M x="N + T"/></td><td><M x="(N + T)^2"/></td><td>{t("none", "없음")}</td></tr>
                    <tr><th>Resampler (BLIP-2)</th><td><M x="m + T"/></td><td><M x="(m + T)^2"/></td><td>{t("none", "없음")}</td></tr>
                    <tr><th>Cross-attention (Flamingo)</th><td><M x="T"/></td><td><M x="T^2"/>{t(", and mT in each inserted layer", ". 추가한 layer마다 mT")}</td><td>{t("new layers", "새 layer 추가")}</td></tr>
                </tbody>
            </table>

            <h3>{t("Training stages", "학습 단계")}</h3>
            <T en={<p>
                At the start of training the projector is random, and its output is meaningless to the language model. If all parts were trained
                together, the large gradients of this phase could damage the pretrained weights. LLaVA therefore proceeds in two stages. In the first,
                the image encoder and the language model are frozen, and only the projector is trained on 595,000 image-caption pairs. In the second,
                the projector and the language model are trained on 158,000 instruction examples (Liu et al., 2023). LLaVA-1.5 uses 665,000 examples
                in this stage and an input resolution of 336 pixels. The decoder of this page starts from random weights, so it is trained in a single
                stage together with the projector.
            </p>} ko={<p>
                학습을 시작할 때 projector는 무작위 상태이고, 그 출력은 language model에 아무 의미가 없다. 모든 부분을 함께 학습하면 이때의 큰 gradient가 pretrained weight를 손상시킬 수 있다. 그래서
                LLaVA는 두 단계로 학습한다. 첫 단계에서는 image encoder와 language model을 고정하고, 이미지와 caption의 쌍 595,000개로 projector만 학습한다. 둘째 단계에서는 instruction
                데이터 158,000개로 projector와 language model을 함께 학습한다(Liu et al., 2023). LLaVA-1.5는 이 단계에서 665,000개를 쓰고 입력 해상도를 336 픽셀로 높였다. 이 페이지의
                decoder는 random weight에서 시작하므로 projector와 함께 한 단계로 학습한다.
            </p>}/>

            <Algorithm code={`def answer(image, question):
    Z ← patch outputs of the frozen CLIP image encoder   # 1
    H ← W₂ ReLU(W₁ LayerNorm(Z) + b₁) + b₂               # 2
    tokens ← question followed by "?"
    repeat:
        X ← [H; embeddings of tokens] + positions
        w ← most probable next word of decoder(X)        # 3
        append w to tokens
    until w = <end>                                      # 4`} steps={[
                {
                    en: "The class token is discarded, and one vector per patch remains.",
                    ko: "Class token은 버리고 patch마다 벡터 하나를 쓴다.",
                },
                {
                    en: "The projector maps the patch vectors to the embedding dimension of the decoder. It is computed once per image.",
                    ko: "Projector는 patch 벡터를 decoder의 embedding 차원으로 옮긴다. 이미지마다 한 번만 계산한다.",
                },
                {
                    en: "The decoder attends to the image tokens and to all previous words.",
                    ko: "Decoder는 image token과 앞의 모든 단어에 attention을 적용한다.",
                },
                {
                    en: "Decoding is greedy and stops at the end token.",
                    ko: "Greedy decoding을 쓰며 end token에서 멈춘다.",
                },
            ]}/>

            <h2>{t("Demo: Questions and Answers", "Demo: 질문과 답")}</h2>
            <T en={<p>
                The decoder (363,011 parameters including the projector) was trained for 6,000 steps on another 60,000 scenes, each with one
                random question. The questions listed are all those with a unique answer for the current scene.
            </p>} ko={<p>
                Decoder(projector를 포함해 파라미터 363,011개)는 다른 장면 60,000개로 6,000 step 학습했으며, 장면마다 질문 하나를 무작위로
                골랐다. 아래에 나열된 질문은 현재 장면에서 답이 하나로 정해지는 질문 전부이다.
            </p>}/>
            <VlmLab part="vlm"/>

            <h2>{t("Results: Answers", "결과: 답")}</h2>
            <T en={<p>
                Table 3 gives the fraction of exactly correct answers on new scenes, 300 of one to three objects and 100 of four objects. Scenes
                of four objects never occur in training.
            </p>} ko={<p>
                표 3은 새 장면에서 답이 정확히 맞은 비율이다. 물체가 1~3개인 장면 300개와 4개인 장면 100개를 썼다. 물체가 4개인 장면은 학습에
                한 번도 나오지 않는다.
            </p>}/>
            <table>
                <caption>{t("Table 3. Exact-match accuracy of the vision-language model", "표 3. Vision-language model의 exact-match accuracy")}</caption>
                <thead><tr><th>{t("question", "질문")}</th><th>{t("1–3 objects", "물체 1~3개")}</th><th>{t("4 objects", "물체 4개")}</th></tr></thead>
                <tbody>
                    <tr><th>describe the image</th><td>0.977</td><td>0.000</td></tr>
                    <tr><th>how many objects are there</th><td>1.000</td><td>0.000</td></tr>
                    <tr><th>what color is the …</th><td>1.000</td><td>0.994</td></tr>
                    <tr><th>what is at the …</th><td>0.998</td><td>0.983</td></tr>
                    <tr><th>where is the …</th><td>0.995</td><td>0.951</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Questions about one object transfer to scenes of four objects with little loss, because the attention of the answer
                concentrates on the patches of that object, as Figure 2 shows. Questions about the whole scene fail completely. The
                model never produced the word “four” or a caption of four objects in training, and it ends every description after
                three objects. The output of the image encoder represents the fourth object, as the questions about one object show,
                but the decoder has not learned to generate it.
            </p>} ko={<p>
                물체 하나에 대한 질문은 물체가 4개인 장면에서도 정확도가 거의 떨어지지 않는다. 그림 2에서 보듯 답의 attention이 해당 물체의 patch에 집중되기 때문이다. 반면 장면
                전체에 대한 질문은 모두 틀린다. 모델은 학습에서 “four”라는 단어나 물체 네 개를 적은 caption을 생성한 적이 없으며, 모든 설명을 물체 세 개까지만 생성한다. 물체 하나에
                대한 질문의 결과로 보아 image encoder의 출력에는 네 번째 물체가 나타나 있지만, decoder는 그것을 답으로 생성하도록 학습되지 않았다.
            </p>}/>

            <h2>{t("Resolution and Token Count", "해상도와 token 수")}</h2>
            <T en={<p>
                Text in a document or a distant object occupies few pixels, so many tasks require a high resolution. With a patch size of 14 the number of
                image tokens is <M x="(R/14)^2"/> for a square image of <M x="R"/> pixels:
            </p>} ko={<p>
                문서의 글자나 멀리 있는 물체는 적은 수의 픽셀만 차지하므로 높은 해상도가 필요한 task가 많다. Patch 크기가 14이면 한 변이 <M x="R"/> 픽셀인 정사각형 이미지의 image token
                수는 <M x="(R/14)^2"/>이다.
            </p>}/>
            <table>
                <caption>{t("Table 4. Image tokens for patches of 14 pixels", "표 4. Patch가 14 픽셀일 때 image token의 수")}</caption>
                <thead><tr><th>{t("side R (pixels)", "한 변 R(픽셀)")}</th><th>224</th><th>336</th><th>448</th><th>672</th><th>1008</th></tr></thead>
                <tbody>
                    <tr><th>{t("one token per patch", "patch마다 token 하나")}</th><td>256</td><td>576</td><td>1,024</td><td>2,304</td><td>5,184</td></tr>
                    <tr><th>{t("2 × 2 patches merged", "patch 2 × 2개를 병합")}</th><td>64</td><td>144</td><td>256</td><td>576</td><td>1,296</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Doubling the resolution multiplies the tokens by 4 and the scores among them by 16. A frozen encoder also expects the resolution of its
                training. Models therefore resize, split a large image into tiles, or train an encoder for variable sizes. Qwen2-VL takes the last approach.
                It encodes an image at its own resolution, merges every <M x="2 \times 2"/> neighbouring tokens with an MLP, and extends rotary positions
                to time, height and width (Wang et al., 2024).
            </p>} ko={<p>
                해상도를 두 배로 하면 token은 4배, token 사이의 score는 16배가 된다. 또한 frozen encoder는 학습할 때의 해상도를 전제로 한다. 그래서 이미지의 크기를 바꾸거나, 큰 이미지를
                tile로 나누거나, 여러 크기를 받는 encoder를 학습한다. Qwen2-VL은 마지막 방법을 쓴다. 이미지를 원래 해상도로 encoding하고, 이웃한 <M x="2 \times 2"/>개의 token을 MLP로
                병합하며, rotary position을 시간, 높이, 너비로 확장한다(Wang et al., 2024).
            </p>}/>

            <h2>Grounding</h2>
            <T en={<p>
                Grounding is the task of locating the object that a phrase refers to. A language model can express a location without a new output
                layer by writing the corners of a bounding box as text. Qwen2-VL normalises the coordinates to the range from 0 to 1,000, so they do not
                depend on the image size. For an image 1,920 pixels wide, one unit then corresponds to 1.92 pixels, which bounds the precision. A
                predicted box <M x="A"/> is compared with the reference box <M x="B"/> by the intersection over union,{" "}
                <M x="\operatorname{IoU} = |A \cap B| / |A \cup B|"/>. For the boxes (100, 200, 300, 400) and (150, 200, 350, 400), the intersection
                is <M x="150 \cdot 200 = 30{,}000"/>, the union <M x="40{,}000 + 40{,}000 - 30{,}000 = 50{,}000"/>, and the IoU 0.6. For a robot this
                output is of direct use, since a box with a depth measurement determines a position in space.
            </p>} ko={<p>
                Grounding은 어떤 표현이 가리키는 물체의 위치를 찾는 task이다. Bounding box의 꼭짓점을 글로 쓰면 새로운 출력층 없이 language model로 위치를 나타낼 수 있다. Qwen2-VL은 좌표를
                0에서 1,000의 범위로 normalize하므로 좌표가 이미지 크기에 의존하지 않는다. 너비가 1,920 픽셀인 이미지에서 한 단위는 1.92 픽셀이며, 정밀도는 이 값으로 제한된다. 예측한
                box <M x="A"/>와 정답 box <M x="B"/>는 intersection over union,{" "}
                <M x="\operatorname{IoU} = |A \cap B| / |A \cup B|"/>로 비교한다. Box가 (100, 200, 300, 400)과 (150, 200, 350, 400)이면 교집합은{" "}
                <M x="150 \cdot 200 = 30{,}000"/>, 합집합은 <M x="40{,}000 + 40{,}000 - 30{,}000 = 50{,}000"/>이고 IoU는 0.6이다. Box와 depth 측정값이 있으면 공간의
                위치가 정해지므로, 로봇은 이 출력을 직접 쓸 수 있다.
            </p>}/>

            <h2>{t("Failure Modes and Limitations", "실패 유형과 한계")}</h2>
            <T en={<ul>
                <li><strong>Information lost in the encoder.</strong> The projector and the decoder can use only what the frozen encoder represents. Tong
                    et al. (2024) searched for pairs of visibly different images with a CLIP cosine similarity above 0.95 and a similarity below 0.6 in a
                    self-supervised encoder. On questions about such pairs, concerning for example orientation, counting or viewpoint, most
                    multimodal models scored below random guessing.</li>
                <li><strong>Object hallucination.</strong> Models generate statements about objects that are not present. CHAIR measures the fraction of
                    mentioned objects that are absent from the image (Rohrbach et al., 2018). POPE asks “Is there a … in the image?” for equally many
                    present and absent objects (Y. Li et al., 2023). Errors are more frequent for objects that often occur in the instruction data or
                    together with the objects shown. The language model then contributes a prior that the image does not support.</li>
                <li><strong>Composition and counting.</strong> Table 1 and the cited work show that sensitivity to word order depends on the
                    training data. Table 3 shows that a decoder does not generate counts beyond those in training.</li>
                <li><strong>Scope of this experiment.</strong> Real images are far more varied than these scenes. The model answers in a fixed
                    vocabulary, reads a single image and does not act. The next page connects the same kind of model to the actions of a robot.</li>
            </ul>} ko={<ul>
                <li><strong>Encoder에서 사라진 정보.</strong> Projector와 decoder는 frozen encoder가 표현한 정보만 쓸 수 있다. Tong et al.(2024)은 눈으로 보면 분명히 다르지만 CLIP의
                    cosine similarity는 0.95보다 크고 self-supervised encoder의 similarity는 0.6보다 작은 이미지 쌍을 찾았다. 방향, 개수, 시점 등 이런 쌍에 대한 질문에서 대부분의
                    multimodal model은 무작위로 추측할 때보다 낮은 점수를 얻었다.</li>
                <li><strong>Object hallucination.</strong> 모델은 이미지에 없는 물체에 대한 문장을 생성하기도 한다. CHAIR는 언급한 물체 중 이미지에 없는 것의 비율을 측정한다(Rohrbach et
                    al., 2018). POPE는 이미지에 있는 물체와 없는 물체를 같은 수로 골라 “Is there a … in the image?”라고 묻는다(Y. Li et al., 2023). Instruction 데이터에 자주
                    나오거나 이미지 속 물체와 자주 함께 나오는 물체에서 오류가 더 많다. 이때 language model의 prior가 이미지에 근거하지 않은 답을 만든다.</li>
                <li><strong>Composition과 개수.</strong> 표 1과 인용한 연구에 따르면 단어 순서에 대한 민감도는 학습 데이터에 달려 있다. 표 3은 decoder가 학습에 나온 범위를 넘는 개수를
                    생성하지 못함을 보여 준다.</li>
                <li><strong>실험의 범위.</strong> 실제 이미지는 이 장면보다 훨씬 다양하다. 이 모델은 정해진 단어로만 답하고, 이미지 한 장만 읽으며, 행동하지 않는다. 다음 페이지에서는 같은
                    종류의 모델을 로봇의 행동에 연결한다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/multimodal/clip.py", code: clip}, {path: "python/ai/multimodal/vlm.py", code: vlm},
                {path: "document/src/engine/vlm.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>A. Dosovitskiy et al., <a href="https://arxiv.org/abs/2010.11929">An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale</a>, 2020.</li>
                <li>A. Radford et al., <a href="https://arxiv.org/abs/2103.00020">Learning Transferable Visual Models From Natural Language Supervision</a>, 2021.</li>
                <li>A. van den Oord, Y. Li, O. Vinyals, <a href="https://arxiv.org/abs/1807.03748">Representation Learning with Contrastive Predictive Coding</a>, 2018.</li>
                <li>X. Zhai et al., <a href="https://arxiv.org/abs/2303.15343">Sigmoid Loss for Language Image Pre-Training</a>, 2023.</li>
                <li>M. Yuksekgonul et al., <a href="https://arxiv.org/abs/2210.01936">When and Why Vision-Language Models Behave like Bags-of-Words, and What to Do About It?</a>, 2023.</li>
                <li>H. Liu et al., <a href="https://arxiv.org/abs/2304.08485">Visual Instruction Tuning</a>, 2023.</li>
                <li>H. Liu et al., <a href="https://arxiv.org/abs/2310.03744">Improved Baselines with Visual Instruction Tuning</a>, 2023.</li>
                <li>J.-B. Alayrac et al., <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, 2022.</li>
                <li>J. Li et al., <a href="https://arxiv.org/abs/2301.12597">BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models</a>, 2023.</li>
                <li>P. Wang et al., <a href="https://arxiv.org/abs/2409.12191">Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution</a>, 2024.</li>
                <li>S. Tong et al., <a href="https://arxiv.org/abs/2401.06209">Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs</a>, 2024.</li>
                <li>A. Rohrbach et al., <a href="https://arxiv.org/abs/1809.02156">Object Hallucination in Image Captioning</a>, 2018.</li>
                <li>Y. Li et al., <a href="https://arxiv.org/abs/2305.10355">Evaluating Object Hallucination in Large Vision-Language Models</a>, 2023.</li>
            </ul>
        </>
    )
}

export default Vlm
