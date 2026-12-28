import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import BoundLab from "../views/BoundLab"
import PredictorLab from "../views/PredictorLab"
import SphereLab from "../views/SphereLab"
import python from "../../../python/ai/representation/contrastive.py?raw"
import training from "../../../python/ai/representation/train_ssl.py?raw"
import typescript from "../engine/contrastive.ts?raw"

const SelfSupervised = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A supervised image classifier needs a label for every training image. Self-supervised learning replaces the label by a target that is computed from the image itself, and uses the trained encoder afterward for tasks with few labels. This page treats
                three families of targets: contrastive learning, in which two views of one image must be recognized among the views of other images; objectives without negatives, which need a mechanism against constant embeddings; and the prediction of masked parts of the image,
                either as pixels or as embeddings. Six objectives are trained on handwritten digits without labels, and the resulting encoder is compared with supervised training.
            </p>} ko={<p>
                Supervised image classifier는 모든 학습 이미지에 label이 필요하다. Self-supervised learning은 label 대신 이미지 자체에서 계산한 target으로 encoder를 학습하고, 학습한 encoder를 label이 적은 task에 사용한다. 이 페이지에서는 target을 세 부류로 나누어 다룬다. 첫째는
                한 이미지의 두 view를 다른 이미지의 view들 가운데에서 찾는 contrastive learning이다. 둘째는 negative를 쓰지 않는 목적함수이며, embedding이 상수가 되는 것을 막는 장치가 필요하다. 셋째는 이미지의 masked 부분을 픽셀 또는 embedding으로 예측하는 방법이다. 여섯 가지 목적함수로
                손글씨 숫자를 label 없이 학습하고, 그 encoder를 supervised 학습과 비교한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Let <M x="x"/> be an image without a label. A random augmentation <M x="t"/>, for example a crop, a rotation or a change of color, produces a view <M x="t(x)"/> that shows the same content. An encoder maps a view to a representation, and a
                small projection head maps the representation to a unit vector:
            </p>} ko={<p>
                <M x="x"/>를 label이 없는 이미지라 하자. Crop, 회전, 색의 변경과 같은 무작위 augmentation <M x="t"/>는 같은 내용을 담은 view <M x="t(x)"/>를 만든다. Encoder는 view를 representation에 대응시키고, 작은 projection head는 representation을 단위 벡터에 대응시킨다.
            </p>}/>
            <Equation x="h = e_\theta(t(x)) \in \mathbb{R}^m, \qquad u = \frac{g_\theta(h)}{\lVert g_\theta(h) \rVert} \in \mathbb{S}^{d-1}" terms={[
                ["t", t("new term: random augmentation, drawn again for every view", "새로 추가된 항. 무작위 augmentation. View마다 새로 뽑는다")],
                ["e_\\theta, h", t("encoder and representation of dimension m", "encoder와 차원이 m인 representation")],
                ["g_\\theta", t("projection head, a small MLP that is discarded after training", "projection head. 학습이 끝나면 버리는 작은 MLP")],
                ["u", t("embedding, a unit vector", "embedding. 단위 벡터")],
                ["\\mathbb{S}^{d-1}", t("unit sphere in d dimensions", "d차원 공간의 단위 구면")],
                ["\\theta", t("trained parameters", "학습되는 파라미터")],
            ]}/>
            <T en={<p>
                The training objective is a function of the embeddings of two views, and its value is not of interest in itself. The quality of the representation is measured by a linear probe: the encoder is frozen, and a linear classifier is trained on <M x="h"/> with
                labeled images. A high accuracy means that the classes are linearly separable in <M x="h"/>, although no label was used to train the encoder. The choice of the augmentation determines what the representation ignores. If the views differ in color, an encoder
                with equal embeddings for both cannot represent the color.
            </p>} ko={<p>
                학습의 목적함수는 두 view의 embedding에 대한 함수이며, 그 값 자체는 관심의 대상이 아니다. Representation의 품질은 linear probe로 측정한다. Encoder를 고정하고, label이 있는 이미지로 <M x="h"/>에 대한 linear classifier를 학습하는 방법이다. 정확도가 높으면 encoder를 학습할 때
                label을 쓰지 않았는데도 <M x="h"/>에서 class가 linearly separable하다는 뜻이다. Representation이 무엇을 무시하는지는 augmentation의 선택이 정한다. 두 view의 색이 다르면, 둘의 embedding을 같게 만드는 encoder는 색을 나타낼 수 없다.
            </p>}/>

            <h2>Contrastive Learning</h2>
            <T en={<p>
                In a batch of <M x="N"/> images, <M x="u_i"/> and <M x="v_i"/> are the embeddings of two views of image <M x="i"/>. The pair <M x="(u_i, v_i)"/> is called positive, and the pairs <M x="(u_i, v_j)"/> with <M x="j \ne i"/> are called negatives. The InfoNCE
                loss (van den Oord et al., 2018) is the cross-entropy of a classification that has to find the positive of <M x="u_i"/> among <M x="N"/> candidates:
            </p>} ko={<p>
                이미지 <M x="N"/>개의 batch에서 <M x="u_i"/>와 <M x="v_i"/>를 이미지 <M x="i"/>의 두 view에 대한 embedding이라 하자. 쌍 <M x="(u_i, v_i)"/>를 positive, <M x="j \ne i"/>인 쌍 <M x="(u_i, v_j)"/>를 negative라 한다. InfoNCE loss(van den Oord et al., 2018)는{" "}
                <M x="u_i"/>의 positive를 후보 <M x="N"/>개 중에서 찾는 분류의 cross-entropy이다.
            </p>}/>
            <Equation x="\mathcal{L}_N = -\frac1N \sum_{i=1}^{N} \log p_{ii}, \qquad p_{ij} = \frac{e^{u_i^\top v_j / \tau}}{\sum_{k=1}^{N} e^{u_i^\top v_k / \tau}}" terms={[
                ["u_i, v_i", t("new terms: unit embeddings of the two views of image i", "새로 추가된 항. 이미지 i의 두 view에 대한 단위 embedding")],
                ["p_{ij}", t("new term: probability that candidate j is the positive of view i", "새로 추가된 항. 후보 j가 view i의 positive일 확률")],
                ["\\tau", t("temperature", "temperature")],
                ["N", t("batch size, the number of candidates", "batch size. 후보의 수")],
                ["\\mathcal{L}_N", t("InfoNCE loss", "InfoNCE loss")],
            ]}/>
            <T en={<p>
                In practice, the loss is averaged with the one in which <M x="u"/> and <M x="v"/> are exchanged. SimCLR (Chen et al., 2020) also uses the other views on the side of <M x="u_i"/> as negatives. The page <PageLink slug="vlm"/> applies the same loss to
                pairs of an image and its caption.
            </p>} ko={<p>
                실제로는 <M x="u"/>와 <M x="v"/>를 맞바꾼 loss와 평균하여 사용한다. SimCLR(Chen et al., 2020)은 <M x="u_i"/> 쪽의 다른 view도 negative로 쓴다. <PageLink slug="vlm"/> 페이지에서는 같은 loss를 이미지와 caption의 쌍에 적용한다.
            </p>}/>
            <Theorem title={t("gradient of the InfoNCE loss", "InfoNCE loss의 gradient")}>
                <Equation x="\frac{\partial \mathcal{L}_N}{\partial u_i} = \frac{1}{N\tau} \sum_{j=1}^{N} \big(p_{ij} - [i = j]\big)\, v_j = -\frac{1}{N\tau} \Big( (1 - p_{ii})\, v_i - \sum_{j \ne i} p_{ij}\, v_j \Big)" terms={[
                    ["[i = j]", t("1 if i = j, otherwise 0", "i = j이면 1, 아니면 0")],
                    ["p_{ij}", t("probability of candidate j for view i", "view i에 대한 후보 j의 확률")],
                    ["u_i, v_j", t("embeddings, here before the normalization is taken into account", "embedding. Normalization의 미분은 포함하지 않는다")],
                    ["N, \\tau", t("batch size and temperature", "batch size와 temperature")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Let <M x="S_{ij} = u_i^\top v_j / \tau"/>. For row <M x="i"/>, <M x="-\log p_{ii} = -S_{ii} + \log \sum_k e^{S_{ik}}"/>. The derivative of the first term with respect to <M x="S_{ij}"/> is <M x="-[i = j]"/>, and that of the second is{" "}
                    <M x="e^{S_{ij}} / \sum_k e^{S_{ik}} = p_{ij}"/>. The other rows do not contain <M x="u_i"/>. The chain rule with <M x="\partial S_{ij} / \partial u_i = v_j / \tau"/> and the factor <M x="1/N"/> give the first form. The second separates the
                    term <M x="j = i"/>. The normalization of <M x="u_i"/> adds one further step, which removes the component of the gradient along <M x="u_i"/>.
                </p>} ko={<p>
                    <M x="S_{ij} = u_i^\top v_j / \tau"/>라 하자. 행 <M x="i"/>에서 <M x="-\log p_{ii} = -S_{ii} + \log \sum_k e^{S_{ik}}"/>이다. 첫째 항을 <M x="S_{ij}"/>로 미분하면 <M x="-[i = j]"/>이고, 둘째 항을 미분하면{" "}
                    <M x="e^{S_{ij}} / \sum_k e^{S_{ik}} = p_{ij}"/>이다. 다른 행에는 <M x="u_i"/>가 없다. <M x="\partial S_{ij} / \partial u_i = v_j / \tau"/>와 chain rule을 적용하고 <M x="1/N"/>을 곱하면 첫째 식을 얻는다. 둘째 식은{" "}
                    <M x="j = i"/>인 항을 분리한 것이다. <M x="u_i"/>의 normalization까지 미분하면 gradient에서 <M x="u_i"/> 방향의 성분이 제거된다.
                </p>}/>
            </Proof>
            <T en={<p>
                A gradient step moves <M x="u_i"/> toward its positive with weight <M x="1 - p_{ii}"/> and away from the negatives in proportion to <M x="p_{ij}"/>. These weights sum to the same value, <M x="\sum_{j \ne i} p_{ij} = 1 - p_{ii}"/>. A negative that is
                already dissimilar has almost no influence, and the most similar one, called a hard negative, dominates. The temperature controls this concentration. If two candidates differ in cosine similarity by <M x="\delta"/>, their probabilities differ by the
                factor <M x="e^{\delta/\tau}"/>. For <M x="\delta = 0.1"/> this is 1.1 at <M x="\tau = 1"/> and 2.7 at <M x="\tau = 0.1"/>. Since the similarities lie in <M x="[-1, 1]"/>, the loss cannot become smaller than{" "}
                <M x="\log(1 + (N-1)\, e^{-2/\tau})"/>, and a small temperature is necessary for a large batch.
            </p>} ko={<p>
                Gradient step은 <M x="u_i"/>를 weight <M x="1 - p_{ii}"/>로 positive 쪽으로 옮기고, <M x="p_{ij}"/>에 비례하여 negative에서 멀어지게 한다. <M x="\sum_{j \ne i} p_{ij} = 1 - p_{ii}"/>이므로 두 weight의 합은 같다. 이미 similarity가 낮은 negative는 거의 영향을 주지 않으며,
                similarity가 가장 높은 negative가 gradient를 좌우한다. 이를 hard negative라 한다. 이 집중의 정도는 temperature가 정한다. 두 후보의 cosine similarity가 <M x="\delta"/>만큼 다르면 확률은 <M x="e^{\delta/\tau}"/>배 다르다. <M x="\delta = 0.1"/>일 때 이 값은{" "}
                <M x="\tau = 1"/>에서 1.1, <M x="\tau = 0.1"/>에서 2.7이다. Similarity의 범위가 <M x="[-1, 1]"/>이므로 loss는 <M x="\log(1 + (N-1)\, e^{-2/\tau})"/>보다 작아질 수 없고, batch가 크면 temperature가 작아야 한다.
            </p>}/>
            <Example title={t("three images on a circle", "원 위의 이미지 세 개")}>
                <T en={<p>
                    Let <M x="d = 2"/>, and let the first views have the angles 0°, 60° and 180° and the second views the angles 20°, 50° and 170°. The similarities are the cosines of the differences. For <M x="\tau = 0.5"/>,
                </p>} ko={<p>
                    <M x="d = 2"/>이고 첫째 view의 각도가 0°, 60°, 180°, 둘째 view의 각도가 20°, 50°, 170°라고 하자. Similarity는 각도 차이의 cosine이다. <M x="\tau = 0.5"/>이면 다음과 같다.
                </p>}/>
                <Equation x="(u_i^\top v_j) = \begin{pmatrix} 0.940 & 0.643 & -0.985 \\ 0.766 & 0.985 & -0.342 \\ -0.940 & -0.643 & 0.985 \end{pmatrix}, \quad p = \begin{pmatrix} 0.636 & 0.351 & 0.014 \\ 0.376 & 0.583 & 0.041 \\ 0.020 & 0.036 & 0.944 \end{pmatrix}" terms={[
                    ["(u_i^\\top v_j)", t("cosine similarities, one row per first view", "cosine similarity. 첫째 view마다 한 행")],
                    ["p", t("softmax of the similarities divided by 0.5, over each row", "similarity를 0.5로 나눈 값의 행별 softmax")],
                ]}/>
                <T en={<p>
                    The loss is <M x="(0.453 + 0.540 + 0.058)/3 = 0.350"/>. For the first image, the hard negative <M x="v_2"/> receives 26 times the weight of <M x="v_3"/>. With <M x="\tau = 0.1"/> the loss of the same embeddings is 0.052, and for equal embeddings it
                    is <M x="\log 3 = 1.099"/> at every temperature.
                </p>} ko={<p>
                    Loss는 <M x="(0.453 + 0.540 + 0.058)/3 = 0.350"/>이다. 첫째 이미지에서 hard negative인 <M x="v_2"/>의 weight는 <M x="v_3"/>의 26배이다. 같은 embedding에서 <M x="\tau = 0.1"/>이면 loss는 0.052이다. Embedding이 모두 같으면 temperature에 관계없이{" "}
                    <M x="\log 3 = 1.099"/>이다.
                </p>}/>
            </Example>

            <h2>{t("Alignment and Uniformity", "Alignment와 uniformity")}</h2>
            <T en={<p>
                Wang and Isola (2020) describe the distribution of the embeddings by two quantities. The alignment loss is the mean squared distance of positives. The uniformity loss is the logarithm of the mean of a Gaussian potential between independent images:
            </p>} ko={<p>
                Wang과 Isola(2020)는 embedding의 분포를 두 양으로 나타낸다. Alignment loss는 positive 사이의 거리의 제곱의 평균이다. Uniformity loss는 서로 독립인 이미지 사이의 Gaussian potential의 평균에 log를 취한 값이다.
            </p>}/>
            <Equation x="\mathcal{L}_{\text{align}} = \mathbb{E}\, \lVert u - v \rVert^2, \qquad \mathcal{L}_{\text{uniform}}(s) = \log \mathbb{E}\, e^{-s \lVert u - v' \rVert^2}" terms={[
                ["(u, v)", t("embeddings of a positive pair", "positive 쌍의 embedding")],
                ["v'", t("new term: embedding of a view of an independent image", "새로 추가된 항. 독립인 다른 이미지의 view에 대한 embedding")],
                ["s", t("scale of the potential, 2 in the demo", "potential의 scale. 데모에서는 2")],
                ["\\mathbb{E}", t("mean over images and augmentations", "이미지와 augmentation에 대한 평균")],
            ]}/>
            <T en={<p>
                Alignment is 0 if both views have the same embedding. Uniformity is at most 0, with equality if all embeddings are equal, and the uniform distribution on the sphere is its unique minimizer (Wang and Isola, 2020). For <M x="d = 3"/> and{" "}
                <M x="s = 2"/>, the minimum is <M x="\log((1 - e^{-8})/8) = -2.08"/>. Constant embeddings have perfect alignment and the worst uniformity. The next theorem relates both quantities to InfoNCE.
            </p>} ko={<p>
                두 view의 embedding이 같으면 alignment는 0이다. Uniformity는 0 이하이고 모든 embedding이 같을 때 0이며, 구면 위의 균등 분포가 유일한 최소점이다(Wang and Isola, 2020). <M x="d = 3"/>, <M x="s = 2"/>일 때 최솟값은{" "}
                <M x="\log((1 - e^{-8})/8) = -2.08"/>이다. Embedding이 상수이면 alignment는 가장 좋고 uniformity는 가장 나쁘다. 다음 정리는 두 양과 InfoNCE의 관계를 나타낸다.
            </p>}/>
            <Theorem title={t("InfoNCE with many negatives", "Negative가 많을 때의 InfoNCE")}>
                <T en={<p>
                    Let the pairs <M x="(u_i, v_i)"/> be independent and identically distributed, and let <M x="v'"/> be an independent copy of <M x="v"/>. For a fixed <M x="\tau"/>,
                </p>} ko={<p>
                    쌍 <M x="(u_i, v_i)"/>가 독립이고 같은 분포를 따르며, <M x="v'"/>이 <M x="v"/>와 같은 분포를 따르는 독립인 확률 변수라고 하자. <M x="\tau"/>를 고정하면 다음이 성립한다.
                </p>}/>
                <Equation x="\begin{gathered} \lim_{N \to \infty} \big( \mathbb{E}\, \mathcal{L}_N - \log N \big) = -\frac{1}{\tau}\, \mathbb{E}\big[ u^\top v \big] + \mathbb{E}_u \log \mathbb{E}_{v'}\, e^{u^\top v'/\tau} \\ \le \frac{1}{2\tau}\, \mathcal{L}_{\text{align}} + \mathcal{L}_{\text{uniform}}\Big(\frac{1}{2\tau}\Big) \end{gathered}" terms={[
                    ["\\mathcal{L}_N", t("InfoNCE loss with N candidates", "후보가 N개인 InfoNCE loss")],
                    ["\\mathbb{E}_u, \\mathbb{E}_{v'}", t("means over a first view and over an independent second view", "첫째 view에 대한 평균과 독립인 둘째 view에 대한 평균")],
                    ["\\mathcal{L}_{\\text{align}}, \\mathcal{L}_{\\text{uniform}}", t("alignment and uniformity losses", "alignment loss와 uniformity loss")],
                    ["\\tau", t("temperature", "temperature")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<><p>
                    All rows have the same expectation, so consider <M x="i = 1"/>. Dividing the sum in the denominator by <M x="N"/> gives
                </p></>} ko={<><p>
                    모든 행의 기댓값이 같으므로 <M x="i = 1"/>인 경우만 본다. 분모의 합을 <M x="N"/>으로 나누면 다음과 같다.
                </p></>}/>
                <Equation x="-\log p_{11} - \log N = -\frac{u_1^\top v_1}{\tau} + \log\Big( \frac1N\, e^{u_1^\top v_1/\tau} + \frac1N \sum_{j=2}^{N} e^{u_1^\top v_j/\tau} \Big)" terms={[
                    ["p_{11}", t("probability of the positive for the first view", "첫째 view에 대한 positive의 확률")],
                    ["v_2, \\dots, v_N", t("negatives, independent of the first pair", "첫째 쌍과 독립인 negative")],
                ]}/>
                <T en={<><p>
                    The first term in the parentheses is at most <M x="e^{1/\tau}/N"/> and tends to 0. Given <M x="u_1"/>, the law of large numbers shows that the second converges almost surely to <M x="\mathbb{E}_{v'}\, e^{u_1^\top v'/\tau}"/>. The parentheses always contain a
                    value between <M x="e^{-1/\tau}"/> and <M x="e^{1/\tau}"/>, so the logarithm is continuous and bounded, and the expectations converge by dominated convergence. This proves the equation.
                </p><p>
                    For unit vectors, <M x="u^\top v = 1 - \tfrac12 \lVert u - v \rVert^2"/>. The first term becomes <M x="-\tfrac1\tau + \tfrac{1}{2\tau}\, \mathcal{L}_{\text{align}}"/> and the second{" "}
                    <M x="\tfrac1\tau + \mathbb{E}_u \log \mathbb{E}_{v'}\, e^{-\lVert u - v' \rVert^2/(2\tau)}"/>. By Jensen's inequality, exchanging <M x="\mathbb{E}_u"/> and the concave logarithm can only increase the value, which gives the inequality.
                </p></>} ko={<><p>
                    괄호 안의 첫째 항은 <M x="e^{1/\tau}/N"/> 이하이므로 0으로 수렴한다. <M x="u_1"/>이 주어지면 큰 수의 법칙에 따라 둘째 항은 거의 확실하게 <M x="\mathbb{E}_{v'}\, e^{u_1^\top v'/\tau}"/>로 수렴한다. 괄호 안의 값은 항상 <M x="e^{-1/\tau}"/> 이상{" "}
                    <M x="e^{1/\tau}"/> 이하이므로 log는 연속이고 유계이다. 따라서 dominated convergence 정리에 의해 기댓값도 수렴하고, 등식이 성립한다.
                </p><p>
                    단위 벡터에서 <M x="u^\top v = 1 - \tfrac12 \lVert u - v \rVert^2"/>이다. 첫째 항은 <M x="-\tfrac1\tau + \tfrac{1}{2\tau}\, \mathcal{L}_{\text{align}}"/>, 둘째 항은{" "}
                    <M x="\tfrac1\tau + \mathbb{E}_u \log \mathbb{E}_{v'}\, e^{-\lVert u - v' \rVert^2/(2\tau)}"/>이 된다. Log는 concave이므로 Jensen 부등식에 따라 <M x="\mathbb{E}_u"/>와 log의 순서를 바꾸면 값이 작아지지 않는다. 이로써 부등식을 얻는다.
                </p></>}/>
            </Proof>
            <T en={<p>
                The first term of the limit attracts positives, and the second repels every embedding from all others. The loss is thus small if the embeddings are invariant under the augmentation and spread over the sphere. The deviation from the limit decreases as{" "}
                <M x="O(N^{-1/2})"/> (Wang and Isola, 2020). SimCLR uses batches of up to 8,192 images for this reason. MoCo (He et al., 2020) instead keeps the embeddings of earlier batches in a queue and computes them with a slowly changing copy of the encoder, so that the
                number of negatives does not depend on the batch size.
            </p>} ko={<p>
                극한의 첫째 항은 positive를 서로 끌어당기고, 둘째 항은 모든 embedding을 서로 밀어낸다. 따라서 embedding이 augmentation에 대해 invariant하고 구면 위에 퍼져 있으면 loss가 작다. 극한과의 차이는 <M x="O(N^{-1/2})"/>로 줄어든다(Wang and Isola, 2020). SimCLR이 최대 8,192장의
                batch를 쓰는 이유가 여기에 있다. MoCo(He et al., 2020)는 이전 batch의 embedding을 queue에 보관하고, encoder를 느리게 따라가는 복사본으로 이를 계산하여 negative의 수가 batch size에 의존하지 않게 한다.
            </p>}/>

            <h2>{t("A Bound on Mutual Information", "Mutual information의 하한")}</h2>
            <T en={<p>
                InfoNCE was introduced as an estimator of the mutual information <M x="I(X; Y)"/>, the Kullback-Leibler divergence of the joint distribution from the product of the marginals. In the following statement the score is an arbitrary function{" "}
                <M x="f(x, y)"/>, for example <M x="u(x)^\top v(y)/\tau"/>.
            </p>} ko={<p>
                InfoNCE는 mutual information <M x="I(X; Y)"/>의 추정량으로 제안되었다. <M x="I(X; Y)"/>는 joint distribution과 marginal의 곱 사이의 Kullback-Leibler divergence이다. 다음 명제에서 score는 임의의 함수 <M x="f(x, y)"/>이며, <M x="u(x)^\top v(y)/\tau"/>가 그
                예이다.
            </p>}/>
            <Theorem title={t("InfoNCE bound", "InfoNCE 하한")}>
                <T en={<p>Let <M x="(x_1, y_1), \dots, (x_N, y_N)"/> be independent pairs from <M x="p(x, y)"/>. For every real function <M x="f"/>,</p>}
                   ko={<p><M x="(x_1, y_1), \dots, (x_N, y_N)"/>을 <M x="p(x, y)"/>에서 독립적으로 뽑은 쌍이라 하자. 모든 실수값 함수 <M x="f"/>에 대해 다음이 성립한다.</p>}/>
                <Equation x="I(X; Y) \;\ge\; \log N - \mathbb{E}\, \mathcal{L}_N, \qquad \log N - \mathbb{E}\, \mathcal{L}_N \;\le\; \log N" terms={[
                    ["I(X; Y)", t("mutual information in nats", "mutual information(nat)")],
                    ["\\mathcal{L}_N", t("InfoNCE loss whose score for a pair is f(x, y)", "쌍의 score가 f(x, y)인 InfoNCE loss")],
                    ["N", t("number of pairs in the batch", "batch에 있는 쌍의 수")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<><p>
                    <em>Step 1.</em> For every function <M x="g"/> with a finite <M x="Z = \mathbb{E}_{p(x)p(y)}\, e^{g}"/>, the density <M x="q = p(x)\, p(y)\, e^{g}/Z"/> satisfies{" "}
                    <M x="0 \le \mathrm{KL}(p(x,y)\, \Vert\, q) = I(X; Y) - \mathbb{E}_{p(x,y)}[g] + \log Z"/>. Hence <M x="I(X; Y) \ge \mathbb{E}_{p(x,y)}[g] - \log Z"/>, the bound of Donsker and Varadhan.
                </p><p>
                    <em>Step 2.</em> Fix <M x="y_2, \dots, y_N"/> and choose
                </p></>} ko={<><p>
                    <em>1단계.</em> <M x="Z = \mathbb{E}_{p(x)p(y)}\, e^{g}"/>가 유한한 모든 함수 <M x="g"/>에 대해 density <M x="q = p(x)\, p(y)\, e^{g}/Z"/>를 정의하면{" "}
                    <M x="0 \le \mathrm{KL}(p(x,y)\, \Vert\, q) = I(X; Y) - \mathbb{E}_{p(x,y)}[g] + \log Z"/>이다. 따라서 <M x="I(X; Y) \ge \mathbb{E}_{p(x,y)}[g] - \log Z"/>이다. 이를 Donsker-Varadhan 하한이라 한다.
                </p><p>
                    <em>2단계.</em> <M x="y_2, \dots, y_N"/>을 고정하고 <M x="g"/>를 다음과 같이 정한다.
                </p></>}/>
                <Equation x="g(x, y) = \log \frac{e^{f(x, y)}}{\frac1N \big( e^{f(x, y)} + \sum_{j=2}^{N} e^{f(x, y_j)} \big)}" terms={[
                    ["g", t("new term: function inserted into the bound of step 1", "새로 추가된 항. 1단계의 하한에 대입하는 함수")],
                    ["f", t("score", "score")],
                    ["y_2, \\dots, y_N", t("independent samples of p(y)", "p(y)에서 독립적으로 뽑은 표본")],
                ]}/>
                <T en={<><p>
                    Since <M x="g \le \log N"/>, <M x="Z"/> is finite. The bound holds for each choice of <M x="y_2, \dots, y_N"/>, so it also holds for the mean over them. With Jensen's inequality, <M x="-\mathbb{E} \log Z \ge -\log \mathbb{E}\, Z"/>, this gives <M x="I(X; Y) \ge \mathbb{E}[g] - \log \mathbb{E}\, Z"/>.
                </p><p>
                    <em>Step 3.</em> In <M x="\mathbb{E}\, Z"/>, the variable <M x="x"/> is independent of <M x="y_1, \dots, y_N"/>, which all have the distribution <M x="p(y)"/>. The mean of <M x="e^{f(x, y_i)} / \tfrac1N \sum_j e^{f(x, y_j)}"/> is therefore the same for
                    every <M x="i"/>. The average of these <M x="N"/> ratios is exactly 1, so <M x="\mathbb{E}\, Z = 1"/> and its logarithm is 0.
                </p><p>
                    <em>Step 4.</em> Under the joint distribution, <M x="g(x_1, y_1) = \log N + \log p_{11}"/>, whose mean is <M x="\log N - \mathbb{E}\, \mathcal{L}_N"/>. This proves the first inequality. The second follows from <M x="p_{11} \le 1"/>, that is{" "}
                    <M x="\mathcal{L}_N \ge 0"/>.
                </p></>} ko={<><p>
                    <M x="g \le \log N"/>이므로 <M x="Z"/>는 유한하다. 하한은 <M x="y_2, \dots, y_N"/>의 모든 값에서 성립하므로 이들에 대한 평균에서도 성립한다. Jensen 부등식 <M x="-\mathbb{E} \log Z \ge -\log \mathbb{E}\, Z"/>를 적용하면 <M x="I(X; Y) \ge \mathbb{E}[g] - \log \mathbb{E}\, Z"/>이다.
                </p><p>
                    <em>3단계.</em> <M x="\mathbb{E}\, Z"/>에서 <M x="x"/>는 <M x="y_1, \dots, y_N"/>과 독립이고, <M x="y_1, \dots, y_N"/>은 모두 분포 <M x="p(y)"/>를 따른다. 따라서 <M x="e^{f(x, y_i)} / \tfrac1N \sum_j e^{f(x, y_j)}"/>의 기댓값은 모든 <M x="i"/>에서 같다. 이{" "}
                    <M x="N"/>개의 비의 평균은 정확히 1이므로 <M x="\mathbb{E}\, Z = 1"/>이고 그 log는 0이다.
                </p><p>
                    <em>4단계.</em> Joint distribution에서 <M x="g(x_1, y_1) = \log N + \log p_{11}"/>이고 그 기댓값은 <M x="\log N - \mathbb{E}\, \mathcal{L}_N"/>이다. 이로써 첫째 부등식을 얻는다. 둘째 부등식은 <M x="p_{11} \le 1"/>, 즉 <M x="\mathcal{L}_N \ge 0"/>에서 나온다.
                </p></>}/>
            </Proof>
            <T en={<p>
                The second inequality limits what a batch can prove: a mutual information of <M x="I"/> nats can be certified only with <M x="N \ge e^{I}"/>. Poole et al. (2019) show that the score with the tightest bound is{" "}
                <M x="f(x, y) = \log p(y \mid x) + c(y)"/> with an arbitrary function <M x="c"/>, and describe the estimator as one with low variance and high bias.
            </p>} ko={<p>
                둘째 부등식은 batch 하나로 보일 수 있는 값의 한계를 나타낸다. Mutual information이 <M x="I"/> nat임을 보이려면 <M x="N \ge e^{I}"/>이어야 한다. Poole et al.(2019)에 따르면 하한이 가장 커지는 score는 임의의 함수 <M x="c"/>에 대해{" "}
                <M x="f(x, y) = \log p(y \mid x) + c(y)"/>이며, 이 추정량은 분산이 작고 bias가 크다.
            </p>}/>
            <Example title={t("a fair bit", "공정한 bit 하나")}>
                <T en={<p>
                    Let <M x="X = Y"/> be a fair bit, so <M x="I(X; Y) = \log 2 = 0.693"/>, and let the score be large for equal bits and small for different ones. The positive then shares its probability with all candidates of the same value. With <M x="k"/> such
                    negatives the loss is <M x="\log(1 + k)"/>, where <M x="k"/> has a binomial distribution. For <M x="N = 2"/>, the loss is <M x="\tfrac12 \log 2 = 0.347"/> and the bound <M x="0.693 - 0.347 = 0.347"/>. For <M x="N = 3"/>, the loss is{" "}
                    <M x="\tfrac12 \log 2 + \tfrac14 \log 3 = 0.621"/> and the bound <M x="1.099 - 0.621 = 0.477"/>. The bound approaches 0.693 as <M x="N"/> grows.
                </p>} ko={<p>
                    <M x="X = Y"/>가 공정한 bit이면 <M x="I(X; Y) = \log 2 = 0.693"/>이다. Score가 같은 bit에서는 매우 크고 다른 bit에서는 매우 작다고 하자. 그러면 positive는 값이 같은 모든 후보와 확률을 나누어 갖는다. 그런 negative가 <M x="k"/>개이면 loss는{" "}
                    <M x="\log(1 + k)"/>이고 <M x="k"/>는 binomial distribution을 따른다. <M x="N = 2"/>이면 loss는 <M x="\tfrac12 \log 2 = 0.347"/>, 하한은 <M x="0.693 - 0.347 = 0.347"/>이다. <M x="N = 3"/>이면 loss는{" "}
                    <M x="\tfrac12 \log 2 + \tfrac14 \log 3 = 0.621"/>, 하한은 <M x="1.099 - 0.621 = 0.477"/>이다. <M x="N"/>이 커지면 하한은 0.693에 수렴한다.
                </p>}/>
            </Example>
            <BoundLab/>
            <T en={<p>
                A large mutual information is not sufficient for a useful representation. It is unchanged by every invertible map of <M x="x"/>, including maps after which no class is linearly separable. Tschannen et al. (2020) therefore attribute the success of these methods
                also to the architecture of the encoder and the form of the score.
            </p>} ko={<p>
                Mutual information이 크다고 해서 representation이 유용한 것은 아니다. Mutual information은 <M x="x"/>에 어떤 가역 변환을 적용해도 변하지 않으며, 그중에는 class를 linearly separable하지 않게 만드는 변환도 있다. Tschannen et al.(2020)은 이러한 방법의 성공 요인으로 encoder의
                architecture와 score의 형태도 들었다.
            </p>}/>

            <h2>{t("Learning without Negatives", "Negative가 없는 학습")}</h2>
            <T en={<p>
                Without the second term of the limit, nothing prevents the encoder from mapping all images to one vector. The loss is then minimal and the representation useless. This is called collapse. BYOL (Grill et al., 2020) and SimSiam (Chen and He, 2021) avoid
                it without negatives. They apply a small network, the predictor <M x="q"/>, to one embedding, and treat the other embedding as a constant:
            </p>} ko={<p>
                극한의 둘째 항이 없으면 encoder가 모든 이미지를 하나의 벡터에 대응시키는 것을 막을 수 없다. 이때 loss는 최소이지만 representation은 쓸모가 없다. 이를 collapse라 한다. BYOL(Grill et al., 2020)과 SimSiam(Chen and He, 2021)은 negative 없이 collapse를 피한다. 한쪽 embedding에
                작은 신경망인 predictor <M x="q"/>를 적용하고, 다른 쪽 embedding은 상수로 취급한다.
            </p>}/>
            <Equation x="\mathcal{L} = 1 - \tfrac12\, \mathbb{E}\big[ \bar q(u)^\top \operatorname{sg}(v) + \bar q(v)^\top \operatorname{sg}(u) \big], \qquad \bar q(u) = \frac{q(u)}{\lVert q(u) \rVert}" terms={[
                ["q, \\bar q", t("new terms: predictor and its normalized output", "새로 추가된 항. Predictor와 normalization한 출력")],
                ["\\operatorname{sg}", t("new term: stop-gradient, the identity whose derivative is set to 0", "새로 추가된 항. Stop-gradient. 미분을 0으로 두는 항등 함수")],
                ["u, v", t("embeddings of the two views", "두 view의 embedding")],
            ]}/>
            <T en={<p>
                In BYOL, <M x="v"/> is computed by a second network, whose weights are an exponential moving average of the trained ones. SimSiam uses the same network for both. In its experiments on ImageNet, a linear classifier reached 67.7% with the stop-gradient and
                0.1% without it, and also 0.1% without the predictor. Tian et al. (2021) explained this behavior with linear networks. The following theorem is the scalar case.
            </p>} ko={<p>
                BYOL은 <M x="v"/>를 둘째 network로 계산하며, 그 weight는 학습되는 weight의 exponential moving average이다. SimSiam은 양쪽에 같은 network를 쓴다. SimSiam의 ImageNet 실험에서 linear classifier의 정확도는 stop-gradient가 있으면 67.7%, 없으면 0.1%였고, predictor가 없을 때도
                0.1%였다. Tian et al.(2021)은 linear network로 이 현상을 설명했다. 다음 정리는 그 scalar 경우이다.
            </p>}/>
            <Theorem title={t("collapse of a linear encoder", "linear encoder의 collapse")}>
                <T en={<p>
                    Let <M x="x"/> have mean 0 and variance 1, and let the views be <M x="x_1 = x + n_1"/> and <M x="x_2 = x + n_2"/> with independent noise of mean 0 and variance <M x="\sigma^2"/>. The encoder is <M x="u = w x_1"/>, the predictor <M x="p u"/>, and the loss{" "}
                    <M x="\tfrac12\, \mathbb{E}(p w x_1 - w x_2)^2"/> with weight decay <M x="\eta > 0"/>. Let <M x="a = 1 + \sigma^2"/>. Under gradient flow:
                </p>} ko={<p>
                    <M x="x"/>의 평균이 0이고 분산이 1이며, 두 view가 <M x="x_1 = x + n_1"/>, <M x="x_2 = x + n_2"/>라고 하자. Noise는 서로 독립이고 평균이 0, 분산이 <M x="\sigma^2"/>이다. Encoder는 <M x="u = w x_1"/>, predictor는 <M x="p u"/>이고, loss는{" "}
                    <M x="\tfrac12\, \mathbb{E}(p w x_1 - w x_2)^2"/>에 weight decay <M x="\eta > 0"/>을 더한 것이다. <M x="a = 1 + \sigma^2"/>이라 하면 gradient flow에서 다음이 성립한다.
                </p>}/>
                <T en={<ol>
                    <li>Without a predictor (<M x="p = 1"/> fixed), <M x="w(t) = w(0)\, e^{-(c\sigma^2 + \eta) t}"/> with <M x="c = 1"/> if the gradient through <M x="w x_2"/> is stopped, and <M x="c = 2"/> otherwise.</li>
                    <li>With a predictor and without a stop-gradient, <M x="|w(t)| \le |w(0)|\, e^{-\lambda t}"/> with <M x="\lambda = a - 1/a + \eta > 0"/>.</li>
                    <li>With both, <M x="w^2 - p^2"/> decays as <M x="e^{-2\eta t}"/>. For <M x="w(0)^2 = p(0)^2"/> and <M x="p(0) > 0"/>, <M x="p"/> follows the equation below.</li>
                </ol>} ko={<ol>
                    <li>Predictor가 없으면(<M x="p = 1"/>로 고정) <M x="w(t) = w(0)\, e^{-(c\sigma^2 + \eta) t}"/>이다. <M x="w x_2"/>를 지나는 gradient를 막으면 <M x="c = 1"/>, 막지 않으면 <M x="c = 2"/>이다.</li>
                    <li>Predictor가 있고 stop-gradient가 없으면 <M x="|w(t)| \le |w(0)|\, e^{-\lambda t}"/>이고 <M x="\lambda = a - 1/a + \eta > 0"/>이다.</li>
                    <li>둘 다 있으면 <M x="w^2 - p^2"/>은 <M x="e^{-2\eta t}"/>에 비례하여 감소한다. <M x="w(0)^2 = p(0)^2"/>이고 <M x="p(0) > 0"/>이면 <M x="p"/>는 아래의 식을 따른다.</li>
                </ol>}/>
                <Equation x="\dot p = -p\, (a p^2 - p + \eta), \qquad p_\pm = \frac{1 \pm \sqrt{1 - 4 \eta a}}{2a}" terms={[
                    ["p", t("weight of the predictor", "predictor의 weight")],
                    ["p_\\pm", t("new terms: nonzero fixed points, which exist if η ≤ 1/(4a)", "새로 추가된 항. 0이 아닌 고정점. η ≤ 1/(4a)일 때 존재한다")],
                    ["a", t("variance of a view, 1 + σ²", "view의 분산. 1 + σ²")],
                    ["\\eta", t("weight decay", "weight decay")],
                    ["w", t("weight of the encoder, here with w² = p²", "encoder의 weight. 여기서는 w² = p²이다")],
                ]}/>
                <T en={<p>
                    If <M x="\eta < 1/(4a)"/> and <M x="p(0) > p_-"/>, then <M x="p \to p_+"/> and <M x="|w| \to p_+ > 0"/>, and the encoder does not collapse. If <M x="p(0) < p_-"/> or <M x="\eta > 1/(4a)"/>, both weights tend to 0.
                </p>} ko={<p>
                    <M x="\eta < 1/(4a)"/>이고 <M x="p(0) > p_-"/>이면 <M x="p \to p_+"/>, <M x="|w| \to p_+ > 0"/>이므로 encoder는 collapse하지 않는다. <M x="p(0) < p_-"/>이거나 <M x="\eta > 1/(4a)"/>이면 두 weight가 모두 0으로 수렴한다.
                </p>}/>
            </Theorem>
            <Proof>
                <T en={<><p>
                    Since <M x="\mathbb{E}\, x_1^2 = \mathbb{E}\, x_2^2 = a"/> and <M x="\mathbb{E}\, x_1 x_2 = 1"/>, the derivative of the loss through the first branch is <M x="\mathbb{E}\big[(p w x_1 - w x_2)\, p x_1\big] = p w (pa - 1)"/> for <M x="w"/> and{" "}
                    <M x="\mathbb{E}\big[(p w x_1 - w x_2)\, w x_1\big] = w^2 (pa - 1)"/> for <M x="p"/>. The second branch, if it is not stopped, contributes <M x="-\mathbb{E}\big[(p w x_1 - w x_2)\, x_2\big] = w (a - p)"/> to the derivative for <M x="w"/>.
                </p><p>
                    <em>Statement 1.</em> For <M x="p = 1"/>, the first branch gives <M x="w(a - 1) = \sigma^2 w"/>, and so does the second. With weight decay, <M x="\dot w = -(c\sigma^2 + \eta)\, w"/>.
                </p><p>
                    <em>Statement 2.</em> The sum of both branches gives <M x="\dot w = -w\, (a p^2 - 2p + a + \eta)"/>. The quadratic function of <M x="p"/> is minimal at <M x="p = 1/a"/> with the value <M x="\lambda = a - 1/a + \eta"/>. Therefore{" "}
                    <M x="\tfrac{d}{dt} \log |w| \le -\lambda"/>. Since <M x="a \ge 1"/> and <M x="\eta > 0"/>, <M x="\lambda"/> is positive.
                </p><p>
                    <em>Statement 3.</em> With the stop-gradient, <M x="\dot w = -p w (pa - 1) - \eta w"/> and <M x="\dot p = -w^2 (pa - 1) - \eta p"/>. Multiplying by <M x="2w"/> and <M x="2p"/> and subtracting gives{" "}
                    <M x="\tfrac{d}{dt}(w^2 - p^2) = -2\eta\, (w^2 - p^2)"/>. If the difference is 0 at the start, it remains 0, and inserting <M x="w^2 = p^2"/> gives the equation for <M x="p"/>. The factor <M x="a p^2 - p + \eta"/> has the zeros <M x="p_\pm"/> and is
                    negative between them. Thus <M x="p"/> increases for <M x="p_- < p < p_+"/> and decreases for <M x="p > p_+"/> and for <M x="0 < p < p_-"/>, which gives the limits. If <M x="4\eta a > 1"/>, the factor is positive everywhere and <M x="p"/> decreases to 0.
                </p></>} ko={<><p>
                    <M x="\mathbb{E}\, x_1^2 = \mathbb{E}\, x_2^2 = a"/>이고 <M x="\mathbb{E}\, x_1 x_2 = 1"/>이다. 따라서 첫째 branch를 지나는 loss의 미분은 <M x="w"/>에 대해 <M x="\mathbb{E}\big[(p w x_1 - w x_2)\, p x_1\big] = p w (pa - 1)"/>, <M x="p"/>에 대해{" "}
                    <M x="\mathbb{E}\big[(p w x_1 - w x_2)\, w x_1\big] = w^2 (pa - 1)"/>이다. 둘째 branch의 gradient를 막지 않으면 <M x="w"/>에 대한 미분에 <M x="-\mathbb{E}\big[(p w x_1 - w x_2)\, x_2\big] = w (a - p)"/>가 더해진다.
                </p><p>
                    <em>명제 1.</em> <M x="p = 1"/>이면 첫째 branch의 미분은 <M x="w(a - 1) = \sigma^2 w"/>이고 둘째 branch의 미분도 같다. Weight decay를 더하면 <M x="\dot w = -(c\sigma^2 + \eta)\, w"/>이다.
                </p><p>
                    <em>명제 2.</em> 두 branch를 더하면 <M x="\dot w = -w\, (a p^2 - 2p + a + \eta)"/>이다. 괄호 안은 <M x="p"/>의 이차 함수이며 <M x="p = 1/a"/>에서 최솟값 <M x="\lambda = a - 1/a + \eta"/>를 갖는다. 따라서{" "}
                    <M x="\tfrac{d}{dt} \log |w| \le -\lambda"/>이다. <M x="a \ge 1"/>이고 <M x="\eta > 0"/>이므로 <M x="\lambda"/>는 양수이다.
                </p><p>
                    <em>명제 3.</em> Stop-gradient가 있으면 <M x="\dot w = -p w (pa - 1) - \eta w"/>, <M x="\dot p = -w^2 (pa - 1) - \eta p"/>이다. 각각 <M x="2w"/>와 <M x="2p"/>를 곱하여 빼면 <M x="\tfrac{d}{dt}(w^2 - p^2) = -2\eta\, (w^2 - p^2)"/>이다. 차가
                    처음에 0이면 계속 0이고, <M x="w^2 = p^2"/>을 대입하면 <M x="p"/>에 대한 식을 얻는다. 인수 <M x="a p^2 - p + \eta"/>의 근은 <M x="p_\pm"/>이고 두 근 사이에서 음수이다. 따라서 <M x="p"/>는 <M x="p_- < p < p_+"/>에서 증가하고, <M x="p > p_+"/>와{" "}
                    <M x="0 < p < p_-"/>에서 감소한다. 여기서 극한을 얻는다. <M x="4\eta a > 1"/>이면 이 인수는 항상 양수이므로 <M x="p"/>는 0으로 감소한다.
                </p></>}/>
            </Proof>
            <T en={<p>
                For <M x="\sigma^2 = 0.5"/> and <M x="\eta = 0.08"/>, the fixed points are <M x="p_- = 0.093"/> and <M x="p_+ = 0.574"/>, and collapse is unavoidable for <M x="\eta > 1/6"/>. With the stop-gradient, the updates are not the gradient of a function of{" "}
                <M x="(w, p)"/>. The solution <M x="p_+"/> is a stable state of the dynamics and not a minimum of the loss, whose minimum remains at <M x="w = 0"/>.
            </p>} ko={<p>
                <M x="\sigma^2 = 0.5"/>, <M x="\eta = 0.08"/>이면 고정점은 <M x="p_- = 0.093"/>, <M x="p_+ = 0.574"/>이고, <M x="\eta > 1/6"/>이면 collapse를 피할 수 없다. Stop-gradient가 있으면 update는 <M x="(w, p)"/>에 대한 어떤 함수의 gradient도 아니다. 해 <M x="p_+"/>는
                dynamics의 안정한 상태이며 loss의 최소점이 아니다. Loss의 최소점은 여전히 <M x="w = 0"/>에 있다.
            </p>}/>
            <PredictorLab/>

            <h3>{t("Centering and Sharpening", "Centering과 sharpening")}</h3>
            <T en={<p>
                DINO (Caron et al., 2021) trains a student network to match the output distribution of a teacher, whose weights are an exponential moving average of the student. Both networks return <M x="K"/> scores:
            </p>} ko={<p>
                DINO(Caron et al., 2021)는 student network가 teacher의 출력 분포를 맞히도록 학습한다. Teacher의 weight는 student의 exponential moving average이다. 두 network는 각각 score <M x="K"/>개를 출력한다.
            </p>}/>
            <Equation x="\begin{gathered} \mathcal{L} = -\sum_{k=1}^{K} P_t(x_1)_k\, \log P_s(x_2)_k, \qquad P_s = \operatorname{softmax}\!\Big(\frac{g_s(x_2)}{\tau_s}\Big), \\ P_t = \operatorname{softmax}\!\Big(\frac{g_t(x_1) - c}{\tau_t}\Big), \qquad c \leftarrow m\, c + (1 - m)\, \overline{g_t} \end{gathered}" terms={[
                ["g_s, g_t", t("scores of the student and the teacher", "student와 teacher의 score")],
                ["P_s, P_t", t("output distributions of the student and the teacher", "student와 teacher의 출력 분포")],
                ["c", t("new term: center, a moving average of the teacher scores", "새로 추가된 항. Center. Teacher score의 moving average")],
                ["\\overline{g_t}", t("mean of the teacher scores over the batch", "batch에 대한 teacher score의 평균")],
                ["\\tau_s, \\tau_t", t("temperatures of student and teacher, in the paper 0.1 and at most 0.07", "student와 teacher의 temperature. 논문에서는 0.1과 0.07 이하")],
                ["m", t("rate of the moving average", "moving average의 비율")],
                ["x_1, x_2", t("two views of one image", "한 이미지의 두 view")],
            ]}/>
            <T en={<p>
                Collapse can take two forms here. If one score dominates for all images, the center approaches this score and removes it from <M x="P_t"/>. For constant teacher scores <M x="g_t = s"/>, the center converges to <M x="s"/> and the target becomes the uniform
                distribution, so centering alone leads to the second form, a uniform output for every image. The low temperature <M x="\tau_t"/>, called sharpening, counteracts it, because it amplifies the remaining differences. Caron et al. (2021) observed that the
                entropy of the teacher tends to 0 without centering and to <M x="\log K"/> without sharpening.
            </p>} ko={<p>
                여기서 collapse는 두 형태로 나타난다. 모든 이미지에서 하나의 score가 가장 크면, center가 그 score에 가까워져 <M x="P_t"/>에서 이를 제거한다. Teacher의 score가 상수 <M x="g_t = s"/>이면 center는 <M x="s"/>로 수렴하고 target은 균등 분포가 된다. 따라서 centering만 쓰면 모든
                이미지에서 출력이 균등해지는 둘째 형태에 이른다. 낮은 temperature <M x="\tau_t"/>는 남아 있는 차이를 확대하여 이를 막으며, sharpening이라 한다. Caron et al.(2021)의 관찰에 따르면 teacher의 entropy는 centering이 없으면 0으로, sharpening이 없으면 <M x="\log K"/>로 수렴한다.
            </p>}/>

            <h3>{t("An Explicit Penalty", "명시적인 penalty")}</h3>
            <T en={<p>
                VICReg (Bardes et al., 2022) needs neither negatives nor a stop-gradient. It adds a condition on the batch to the alignment loss, which excludes constant embeddings directly:
            </p>} ko={<p>
                VICReg(Bardes et al., 2022)에는 negative도 stop-gradient도 필요하지 않다. Alignment loss에 batch에 대한 조건을 더하여 상수인 embedding을 직접 배제한다.
            </p>}/>
            <Equation x="\ell(U) = \frac{\mu}{d} \sum_{k=1}^{d} \max\!\Big(0,\, 1 - \sqrt{\operatorname{Var}(U_{\cdot k}) + \varepsilon}\Big) + \frac{\nu}{d} \sum_{k \ne l} \operatorname{Cov}(U)_{kl}^2" terms={[
                ["U", t("embeddings of the batch before normalization, one row per image", "normalization하지 않은 batch의 embedding. 이미지마다 한 행")],
                ["\\operatorname{Var}(U_{\\cdot k})", t("variance of component k over the batch", "batch에 대한 k번째 성분의 분산")],
                ["\\operatorname{Cov}(U)", t("covariance matrix of the components", "성분들의 covariance matrix")],
                ["\\mu, \\nu", t("weights of the penalties", "penalty의 weight")],
                ["\\varepsilon", t("small constant for a bounded derivative", "미분을 유계로 만드는 작은 상수")],
            ]}/>
            <T en={<p>
                The first sum penalizes every component whose standard deviation is below 1. The second removes correlations, so that the components do not all contain the same information. The penalty is added for both views.
            </p>} ko={<p>
                첫째 합은 표준편차가 1보다 작은 성분에 penalty를 준다. 둘째 합은 상관관계를 제거하여 모든 성분이 같은 정보를 담는 것을 막는다. Penalty는 두 view에 모두 더한다.
            </p>}/>

            <h2>Masked Image Modeling</h2>
            <T en={<p>
                The masked autoencoder (MAE, He et al., 2022) applies the idea of the page <PageLink slug="pretraining"/> to the patches of a Vision Transformer, which are introduced on the page <PageLink slug="vision-transformer"/>. A random subset of the patches is
                removed, and a decoder predicts their pixels:
            </p>} ko={<p>
                Masked autoencoder(MAE, He et al., 2022)는 <PageLink slug="pretraining"/> 페이지의 방법을 Vision Transformer의 patch에 적용한다. Patch로 나누는 방법은 <PageLink slug="vision-transformer"/> 페이지에서 다룬다. 무작위로 고른 patch를 제거하고, decoder가 그 픽셀을 예측한다.
            </p>}/>
            <Equation x="\mathcal{L}_{\text{MAE}} = \mathbb{E}\, \frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \big\lVert \hat x_i(x_{\bar{\mathcal{M}}}) - x_i \big\rVert^2, \qquad \hat x_i^{*} = \mathbb{E}\big[ x_i \mid x_{\bar{\mathcal{M}}} \big]" terms={[
                ["\\mathcal{M}", t("new term: set of masked patches, 75% of all patches", "새로 추가된 항. Masked patch의 집합. 전체 patch의 75%")],
                ["x_{\\bar{\\mathcal{M}}}", t("visible patches", "보이는 patch")],
                ["x_i, \\hat x_i", t("pixels of patch i and their prediction", "patch i의 픽셀과 그 예측")],
                ["\\hat x_i^{*}", t("minimizer of the loss over all functions of the visible patches", "보이는 patch의 모든 함수 중 loss를 최소화하는 함수")],
            ]}/>
            <T en={<p>
                The second equation is the general property of the squared error, which the conditional mean minimizes. No collapse occurs, because the targets are given and do not depend on the encoder. Images are more redundant than text: BERT masks 15% of the tokens,
                whereas MAE masks 75%, so that a patch cannot be interpolated from its neighbors. The encoder processes only the visible quarter of the tokens and therefore computes one sixteenth of the attention scores. The decoder is small and is discarded after
                training. In He et al. (2022), a ViT-L reached 85.9% on ImageNet after fine-tuning and 75.8% with a linear probe. Fine-tuning changes the encoder, whereas the probe requires that the classes are already linearly separable, so the two numbers measure different properties.
            </p>} ko={<p>
                둘째 식은 제곱 오차의 일반적인 성질로, 제곱 오차를 최소화하는 함수는 조건부 기댓값이다. Target이 주어져 있고 encoder에 의존하지 않으므로 collapse는 일어나지 않는다. 이미지는 글보다 중복이 많다. BERT는 token의 15%를 mask하지만 MAE는 75%를 mask하여, 이웃한 patch로 보간할 수 없게
                한다. Encoder는 보이는 1/4의 token만 처리하므로 attention score의 수가 1/16로 줄어든다. Decoder는 작으며 학습이 끝나면 버린다. He et al.(2022)에서 ViT-L의 ImageNet 정확도는 fine-tuning 후 85.9%, linear probe로 75.8%였다. Fine-tuning은
                encoder를 바꾸지만 probe는 class가 이미 linearly separable해야 하므로, 두 수치는 서로 다른 성질을 나타낸다.
            </p>}/>

            <h2>{t("Joint-Embedding Prediction", "Joint-embedding prediction")}</h2>
            <T en={<p>
                The pixels of a masked patch contain details, such as texture, that cannot be predicted from the visible patches and are irrelevant for most tasks, but they contribute to the loss of MAE. I-JEPA (Assran et al., 2023) predicts the embeddings of the masked patches instead. A target encoder processes the complete
                image, the context encoder one large block of it, and a predictor estimates the embeddings of several target blocks from the context and their positions:
            </p>} ko={<p>
                Masked patch의 픽셀에는 texture처럼 보이는 patch로 예측할 수 없고 대부분의 task와 무관한 세부 정보가 있지만, 이것도 MAE의 loss에 포함된다. I-JEPA(Assran et al., 2023)는 픽셀 대신 masked patch의 embedding을 예측한다. Target encoder는 이미지 전체를, context encoder는 큰 block 하나를 처리하고, predictor는 context와 위치로부터
                여러 target block의 embedding을 추정한다.
            </p>}/>
            <Equation x="\mathcal{L} = \frac1B \sum_{b=1}^{B} \sum_{j \in \mathcal{B}_b} \big\lVert q_\phi\big(e_\theta(x_{\mathcal{C}}),\, j\big) - \operatorname{sg}\big(e_{\bar\theta}(x)_j\big) \big\rVert^2, \qquad \bar\theta \leftarrow m\, \bar\theta + (1 - m)\, \theta" terms={[
                ["\\mathcal{B}_b, B", t("new terms: patches of target block b, and the number of blocks, 4 in the paper", "새로 추가된 항. Target block b의 patch와 block의 수. 논문에서는 4")],
                ["\\mathcal{C}", t("new term: patches of the context block, without the target blocks", "새로 추가된 항. Target block을 제외한 context block의 patch")],
                ["e_\\theta, e_{\\bar\\theta}", t("context encoder and target encoder", "context encoder와 target encoder")],
                ["q_\\phi(\\cdot, j)", t("prediction for position j", "위치 j에 대한 예측")],
                ["m", t("rate of the moving average", "moving average의 비율")],
                ["\\operatorname{sg}", t("stop-gradient", "stop-gradient")],
            ]}/>
            <T en={<p>
                The targets now depend on a trained network, so constant embeddings minimize the loss again. As in BYOL, the predictor, the stop-gradient and the moving average prevent this solution in practice. In the experiments of Assran et al. (2023) with 1% of the
                ImageNet labels, targets in the embedding space gave 66.9%, and pixels as targets 40.7%. The method does not require hand-designed augmentations such as changes of color.
            </p>} ko={<p>
                이제 target이 학습되는 network에 의존하므로 상수인 embedding이 다시 loss를 최소화한다. BYOL과 같이 predictor, stop-gradient, moving average가 실제 학습에서 이 해를 막는다. ImageNet label의 1%를 쓴 Assran et al.(2023)의 실험에서 정확도는 embedding을 target으로 쓰면 66.9%, 픽셀을
                target으로 쓰면 40.7%였다. 이 방법에는 색의 변경처럼 사람이 설계한 augmentation이 필요하지 않다.
            </p>}/>
            <table>
                <caption>{t("Table 1. Targets and mechanisms against collapse", "표 1. Target과 collapse를 막는 장치")}</caption>
                <thead><tr><th>{t("method", "방법")}</th><th>target</th><th>{t("against collapse", "collapse를 막는 장치")}</th></tr></thead>
                <tbody>
                    <tr><th>SimCLR, MoCo</th><td>{t("other view among negatives", "negative 가운데의 다른 view")}</td><td>{t("negatives", "negative")}</td></tr>
                    <tr><th>BYOL, SimSiam</th><td>{t("embedding of the other view", "다른 view의 embedding")}</td><td>{t("predictor and stop-gradient", "predictor와 stop-gradient")}</td></tr>
                    <tr><th>DINO</th><td>{t("teacher distribution for the other view", "다른 view에 대한 teacher의 분포")}</td><td>{t("centering and sharpening", "centering과 sharpening")}</td></tr>
                    <tr><th>VICReg</th><td>{t("embedding of the other view", "다른 view의 embedding")}</td><td>{t("variance and covariance penalty", "분산과 covariance에 대한 penalty")}</td></tr>
                    <tr><th>MAE</th><td>{t("pixels of masked patches", "masked patch의 픽셀")}</td><td>{t("not needed, fixed targets", "필요 없음. Target이 고정됨")}</td></tr>
                    <tr><th>I-JEPA</th><td>{t("embeddings of masked patches", "masked patch의 embedding")}</td><td>{t("predictor, stop-gradient and moving average", "predictor, stop-gradient, moving average")}</td></tr>
                </tbody>
            </table>
            <T en={<p>
                DINOv2 (Oquab et al., 2023) and DINOv3 (Siméoni et al., 2025) extend this line of work to larger models and data sets. Their frozen features are used for classification, segmentation and depth estimation without fine-tuning.
            </p>} ko={<p>
                DINOv2(Oquab et al., 2023)와 DINOv3(Siméoni et al., 2025)는 이러한 방법을 더 큰 모델과 데이터로 확장했다. 이들의 frozen feature는 fine-tuning 없이 classification, segmentation, depth estimation에 쓰인다.
            </p>}/>

            <h2>Demo</h2>
            <T en={<p>
                The encoder has the layers of the CNN of the page <PageLink slug="cnn"/> up to a representation of 32 numbers. A projection head with 64 hidden units maps it to the sphere in three dimensions, so that the embeddings can be drawn without a further projection.
                Six objectives were trained on the 60,000 training images of MNIST without labels, for 2,000 steps of 256 images each. A view is rotated by up to 25°, sheared, scaled and shifted, and half of the views lose one square of 8×8 pixels. The temperature of InfoNCE is 0.2. The hidden layers of the projection head and the predictor use batch normalization, and the predictor has ten times the learning rate of the encoder.
            </p>} ko={<p>
                Encoder는 <PageLink slug="cnn"/> 페이지의 CNN과 같은 layer로 이루어지며 32차원 representation을 출력한다. Hidden unit이 64개인 projection head가 이를 3차원 공간의 구면에 대응시키므로, embedding을 다시 투영하지 않고 그대로 그릴 수 있다. 여섯 가지 목적함수를 각각 MNIST의 학습
                이미지 60,000장에서 label 없이, 이미지 256장씩 2,000 step 학습했다. View를 만들 때에는 이미지를 최대 25° 회전하고 shear, 크기, 위치를 바꾸며, view의 절반에서는 8×8 픽셀 정사각형 하나를 지운다. InfoNCE의 temperature는 0.2이다. Projection head와 predictor의 hidden layer에는 batch normalization을 쓰고, predictor의 learning rate는 encoder의 10배이다.
            </p>}/>
            <SphereLab/>
            <T en={<p>
                All runs start from the same weights, with a uniformity of −0.72. InfoNCE reaches −2.04, close to the minimum of −2.08 for the uniform distribution, with an alignment of 0.15. Alignment alone reduces both quantities to 0, so all images have the same
                embedding. The same happens without the stop-gradient and without centering. The complete variants do not collapse and end with a uniformity of −0.74 for the predictor with stop-gradient and −1.22 for centering with sharpening. Images of the same digit form regions,
                although no label was used. For 500 further test images, the most frequent digit among the ten nearest points is correct in 61% of the cases with InfoNCE, 48% with the predictor and 37% with centering, but in at most 15% with a collapsed encoder.
                Three dimensions leave little room for ten classes, and the comparison below uses 64.
            </p>} ko={<p>
                모든 학습은 같은 weight에서 시작하며 이때 uniformity는 −0.72이다. InfoNCE의 uniformity는 −2.04로 균등 분포의 최솟값 −2.08에 가깝고, alignment는 0.15이다. Alignment만 사용하면 두 양이 모두 0이 되어 모든 이미지의 embedding이 같아진다. Stop-gradient가 없을 때와 centering이
                없을 때도 마찬가지이다. 구성 요소를 모두 갖춘 방법은 collapse하지 않으며, 마지막 uniformity는 predictor와 stop-gradient에서 −0.74, centering과 sharpening에서 −1.22이다. Label을 쓰지 않았는데도 같은 숫자의 이미지가 영역을 이룬다. 다른 시험 이미지 500장에서 가장 가까운 점
                10개 중 가장 많은 숫자가 정답인 비율은 InfoNCE 61%, predictor 48%, centering 37%이고, collapse한 encoder에서는 15% 이하이다. 3차원은 class 열 개를 나누기에 좁으므로 아래의 비교에서는 64차원을 쓴다.
            </p>}/>

            <h2>{t("Results: Linear Probe and Supervised Training", "실험 결과: linear probe와 supervised 학습")}</h2>
            <T en={<p>
                For this comparison the encoder has a representation of 128 numbers and the embedding 64 dimensions. The probe is a softmax regression on the frozen representation. The supervised model has the same encoder with a linear classifier and is trained end to
                end on the labeled images alone, with the same augmentation, optimizer and number of steps. Labeled images are drawn with equal numbers per class.
            </p>} ko={<p>
                이 비교에서 representation은 128차원, embedding은 64차원이다. Probe는 고정된 representation에 대한 softmax regression이다. Supervised 모델은 같은 encoder에 linear classifier를 붙인 것이며, label이 있는 이미지만으로 전체를 학습한다. Augmentation, optimizer, step 수는 같다. Label이
                있는 이미지는 class마다 같은 수로 뽑았다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Test accuracy on MNIST by the number of labeled images, mean and range of three runs (%)", "표 2. Label이 있는 이미지의 수에 따른 MNIST 시험 정확도. 세 번 실행한 결과의 평균과 범위(%)")}</caption>
                <thead><tr><th/><th>10</th><th>100</th><th>1,000</th><th>{t("all", "전체")}</th></tr></thead>
                <tbody>
                    <tr><th>{t("probe, random weights", "probe, 무작위 weight")}</th><td>36.6 (32.9, 41.8)</td><td>74.1 (71.6, 76.1)</td><td>87.3 (85.6, 88.9)</td><td>92.6 (91.6, 93.7)</td></tr>
                    <tr><th>{t("probe, InfoNCE", "probe, InfoNCE")}</th><td>55.3 (52.1, 58.4)</td><td>91.7 (90.2, 93.1)</td><td>96.2 (96.1, 96.4)</td><td>98.0 (97.9, 98.2)</td></tr>
                    <tr><th>{t("probe, predictor and stop-gradient", "probe, predictor와 stop-gradient")}</th><td>54.1 (48.6, 59.6)</td><td>91.5 (90.1, 92.4)</td><td>96.2 (95.8, 96.4)</td><td>98.0 (97.9, 98.2)</td></tr>
                    <tr><th>{t("supervised", "supervised 학습")}</th><td>65.2 (62.3, 67.0)</td><td>92.0 (90.2, 93.3)</td><td>97.4 (97.1, 97.6)</td><td>98.2 (97.6, 98.5)</td></tr>
                </tbody>
            </table>
            <T en={<p>
                Without any label, the encoder has learned features from which a linear classifier reaches 91.7% with 100 labeled images, 17.6 percentage points more than with random weights. Both objectives give the same accuracy within the range of the runs. Supervised training
                is nevertheless better or equal in every column. It adapts all weights to the labels, whereas the probe trains only 1,290 numbers, and it uses the same augmentation, which already supplies much of the invariance that the self-supervised encoder has to learn. The
                experiment therefore shows that the representation contains the classes, and it does not show an advantage over supervised training on this simple data set. Fine-tuning of the pretrained encoder was not measured.
            </p>} ko={<p>
                Encoder는 label 없이 학습했지만, 그 feature를 쓰는 linear classifier의 정확도는 label이 있는 이미지 100장에서 91.7%이다. 이는 무작위 weight보다 17.6%p 높다. 두 목적함수의 정확도 차이는 실행 결과의 범위 안에 있다. 그러나 모든 열에서 supervised 학습의 정확도가 더 높거나 비슷하다.
                Supervised 학습은 모든 weight를 label에 맞추지만 probe는 수 1,290개만 학습한다. 또한 supervised 학습도 같은 augmentation을 쓰므로, self-supervised encoder가 학습해야 하는 invariance의 상당 부분이 이미 주어진다. 따라서 이 실험은 representation에 class에 대한 정보가 들어 있음을
                보이지만, 이 단순한 데이터에서 supervised 학습보다 낫다는 것을 보이지는 않는다. Pretrained encoder의 fine-tuning은 측정하지 않았다.
            </p>}/>

            <Algorithm code={`def train_contrastive(images):
    for each step:
        x ← batch of N images
        a, b ← augment(x), augment(x)                # 1
        u ← normalize(g(e(a)))
        v ← normalize(g(e(b)))                       # 2
        S ← u vᵀ / τ                                 # 3
        L ← (cross_entropy(S, 1..N) + cross_entropy(Sᵀ, 1..N)) / 2
        update e and g with the gradient of L
    return e                                         # 4`} steps={[
                {en: <>The two calls draw different transformations. They must preserve what the later task needs.</>,
                    ko: <>두 번의 호출은 서로 다른 변환을 뽑는다. 변환은 이후의 task에 필요한 정보를 보존해야 한다.</>},
                {en: <>Without negatives, a predictor is applied to one side and the gradient is stopped on the other. The lines for <M x="S"/> and the loss are replaced by the mean squared distance.</>,
                    ko: <>Negative를 쓰지 않으면 한쪽에 predictor를 적용하고 다른 쪽의 gradient를 막는다. <M x="S"/>와 loss의 계산은 거리의 제곱의 평균으로 바뀐다.</>},
                {en: <><M x="N^2"/> scores. The correct class of row <M x="i"/> is <M x="i"/>.</>,
                    ko: <>Score는 <M x="N^2"/>개이다. 행 <M x="i"/>의 정답은 <M x="i"/>번째이다.</>},
                {en: <>The projection head is discarded. In SimCLR, the representation before the head was more than 10 percentage points better in a linear probe than the embedding.</>,
                    ko: <>Projection head는 버린다. SimCLR의 linear probe에서 head 이전의 representation은 embedding보다 10%p 이상 나았다.</>},
            ]}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Dependence on the augmentation.</strong> The representation loses everything that the views do not share. In SimCLR, the combination of cropping and color distortion was decisive, and such a choice does not transfer to every type of data.</li>
                <li><strong>False negatives.</strong> Two images of the same class are treated as negatives. With ten equally frequent classes, about one tenth of the negatives show the digit of <M x="u_i"/>, and the loss pushes them apart.</li>
                <li><strong>Loss and quality.</strong> The value of the objective does not measure the representation. A collapsed encoder reaches the minimum of an objective without negatives, and a bound on the mutual information does not determine the accuracy of a
                    probe. A labeled validation set is still needed to compare models.</li>
                <li><strong>Scope of the theory.</strong> The theorem on collapse concerns a scalar linear encoder. For deep networks with normalization layers it explains the roles of the predictor and the stop-gradient, but it does not guarantee that training avoids collapse.</li>
                <li><strong>Scope of the experiment.</strong> MNIST has centered images with ten clearly separated shapes. The numbers of Table 2 show the effect of the amount of labels in this setting and cannot be compared with results on natural images.</li>
            </ul>} ko={<ul>
                <li><strong>Augmentation에 대한 의존성.</strong> 두 view가 공유하지 않는 정보는 representation에서 사라진다. SimCLR에서는 crop과 색 변형의 조합이 결정적이었으며, 이러한 선택이 모든 종류의 데이터에 그대로 적용되지는 않는다.</li>
                <li><strong>False negative.</strong> 같은 class의 두 이미지도 negative로 취급된다. 빈도가 같은 class가 열 개이면 negative의 약 1/10이 <M x="u_i"/>와 같은 숫자이고, loss는 이들을 서로 밀어낸다.</li>
                <li><strong>Loss와 품질.</strong> 목적함수의 값은 representation의 품질을 나타내지 않는다. Negative가 없는 목적함수에서는 collapse한 encoder의 loss가 최소이고, mutual information의 하한이 probe의 정확도를 정하지도 않는다. 모델을 비교하려면 label이 있는 validation 데이터가
                    필요하다.</li>
                <li><strong>이론의 범위.</strong> Collapse에 대한 정리는 scalar linear encoder를 다룬다. Normalization layer가 있는 deep network에 대해서는 predictor와 stop-gradient의 역할을 설명할 뿐이며, 학습에서 collapse가 일어나지 않음을 보장하지는 않는다.</li>
                <li><strong>실험의 범위.</strong> MNIST의 이미지는 가운데에 맞추어져 있고 열 가지 모양이 뚜렷이 구분된다. 표 2의 수치는 이 조건에서 label의 양이 미치는 영향을 보여 주며, 자연 이미지의 결과와 비교할 수 없다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/representation/contrastive.py", code: python}, {path: "python/ai/representation/train_ssl.py", code: training},
                {path: "document/src/engine/contrastive.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>A. van den Oord, Y. Li, O. Vinyals, <a href="https://arxiv.org/abs/1807.03748">Representation Learning with Contrastive Predictive Coding</a>, 2018.</li>
                <li>B. Poole, S. Ozair, A. van den Oord, A. Alemi, G. Tucker, <a href="https://arxiv.org/abs/1905.06922">On Variational Bounds of Mutual Information</a>, ICML, 2019.</li>
                <li>M. Tschannen, J. Djolonga, P. K. Rubenstein, S. Gelly, M. Lucic, <a href="https://arxiv.org/abs/1907.13625">On Mutual Information Maximization for Representation Learning</a>, ICLR, 2020.</li>
                <li>K. He, H. Fan, Y. Wu, S. Xie, R. Girshick, <a href="https://arxiv.org/abs/1911.05722">Momentum Contrast for Unsupervised Visual Representation Learning</a>, CVPR, 2020.</li>
                <li>T. Chen, S. Kornblith, M. Norouzi, G. Hinton, <a href="https://arxiv.org/abs/2002.05709">A Simple Framework for Contrastive Learning of Visual Representations</a>, ICML, 2020.</li>
                <li>T. Wang, P. Isola, <a href="https://arxiv.org/abs/2005.10242">Understanding Contrastive Representation Learning through Alignment and Uniformity on the Hypersphere</a>, ICML, 2020.</li>
                <li>J.-B. Grill, F. Strub, F. Altché, C. Tallec, P. H. Richemond, et al., <a href="https://arxiv.org/abs/2006.07733">Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning</a>, NeurIPS, 2020.</li>
                <li>X. Chen, K. He, <a href="https://arxiv.org/abs/2011.10566">Exploring Simple Siamese Representation Learning</a>, CVPR, 2021.</li>
                <li>Y. Tian, X. Chen, S. Ganguli, <a href="https://arxiv.org/abs/2102.06810">Understanding Self-Supervised Learning Dynamics without Contrastive Pairs</a>, ICML, 2021.</li>
                <li>M. Caron, H. Touvron, I. Misra, H. Jégou, J. Mairal, P. Bojanowski, A. Joulin, <a href="https://arxiv.org/abs/2104.14294">Emerging Properties in Self-Supervised Vision Transformers</a>, ICCV, 2021.</li>
                <li>A. Bardes, J. Ponce, Y. LeCun, <a href="https://arxiv.org/abs/2105.04906">VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning</a>, ICLR, 2022.</li>
                <li>K. He, X. Chen, S. Xie, Y. Li, P. Dollár, R. Girshick, <a href="https://arxiv.org/abs/2111.06377">Masked Autoencoders Are Scalable Vision Learners</a>, CVPR, 2022.</li>
                <li>M. Assran, Q. Duval, I. Misra, P. Bojanowski, P. Vincent, et al., <a href="https://arxiv.org/abs/2301.08243">Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture</a>, CVPR, 2023.</li>
                <li>M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, et al., <a href="https://arxiv.org/abs/2304.07193">DINOv2: Learning Robust Visual Features without Supervision</a>, 2023.</li>
                <li>O. Siméoni, H. V. Vo, M. Seitzer, F. Baldassarre, M. Oquab, et al., <a href="https://arxiv.org/abs/2508.10104">DINOv3</a>, 2025.</li>
            </ul>
        </>
    )
}

export default SelfSupervised
