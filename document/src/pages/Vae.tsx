import {T, useTr} from "../i18n"
import Algorithm from "../ui/Algorithm"
import {Equation, M} from "../ui/math"
import {PageLink} from "../ui/PageLink"
import Source from "../ui/Source"
import {Example, Proof, Theorem} from "../ui/Statement"
import VaeLab from "../views/VaeLab"
import python from "../../../python/ai/generative/vae.py?raw"
import training from "../../../python/ai/generative/train_vae.py?raw"
import typescript from "../engine/vae.ts?raw"

const Vae = () => {
    const t = useTr()
    return (
        <>
            <T en={<p>
                A variational autoencoder (VAE) describes high-dimensional data by a small number of latent variables. A decoder network maps a latent vector to a distribution over the data, and an encoder network approximates the
                inverse problem, the distribution of the latent vector for given data. Both are trained together by maximizing a lower bound on the log-likelihood (Kingma and Welling, 2013; Rezende et al., 2014). This page derives the bound, the
                gradient estimator that makes its optimization practical, and the conditions under which the latent variables lose their information.
            </p>} ko={<p>
                VAE(variational autoencoder)는 고차원 데이터를 소수의 latent variable로 나타낸다. Decoder network는 latent vector를 데이터의 분포로 바꾸고, encoder network는 그 역문제, 즉 데이터가 주어졌을 때 latent vector의 분포를
                근사한다. 두 network는 log-likelihood의 lower bound를 최대화하여 함께 학습한다(Kingma and Welling, 2013; Rezende et al., 2014). 이 페이지에서는 이 bound와, 이를 효율적으로 최적화하는 gradient estimator, 그리고 latent
                variable이 정보를 잃는 조건을 유도한다.
            </p>}/>

            <h2>{t("Problem Statement", "문제 정의")}</h2>
            <T en={<p>
                Given are independent samples of a data vector <M x="\boldsymbol{x} \in \mathbb{R}^D"/>. The model assumes that each sample was generated in two steps. A latent vector <M x="\boldsymbol{z} \in \mathbb{R}^d"/>, <M x="d \ll D"/>, is
                drawn from a fixed prior, and <M x="\boldsymbol{x}"/> is then drawn from a distribution whose parameters are computed from <M x="\boldsymbol{z}"/> by a network. The parameters <M x="\theta"/> are to be chosen such that
                the data are likely:
            </p>} ko={<p>
                데이터 벡터 <M x="\boldsymbol{x} \in \mathbb{R}^D"/>의 독립인 sample이 주어진다. 모델은 각 sample이 두 단계로 생성되었다고 가정한다. 먼저 고정된 prior에서 latent vector <M x="\boldsymbol{z} \in \mathbb{R}^d"/>(<M x="d \ll D"/>)를
                추출하고, network가 <M x="\boldsymbol{z}"/>에서 계산한 파라미터를 갖는 분포에서 <M x="\boldsymbol{x}"/>를 추출한다. 데이터의 likelihood가 커지도록 파라미터 <M x="\theta"/>를 정하는 것이 목표이다.
            </p>}/>
            <Equation x="\begin{gathered} \max_\theta\; \mathbb{E}_{\boldsymbol{x}}\big[\log p_\theta(\boldsymbol{x})\big], \\[4pt] p_\theta(\boldsymbol{x}) = \int p(\boldsymbol{z})\, p_\theta(\boldsymbol{x} \mid \boldsymbol{z})\, d\boldsymbol{z}, \qquad p(\boldsymbol{z}) = \mathcal{N}(\boldsymbol{0}, I) \end{gathered}" terms={[
                ["\\boldsymbol{x}", t("data vector, here a 28 × 28 image with pixels 0 and 1", "데이터 벡터. 여기에서는 pixel이 0 또는 1인 28 × 28 이미지")],
                ["\\boldsymbol{z}", t("new term: latent vector of dimension d", "새로 추가된 항. d차원 latent vector")],
                ["p(\\boldsymbol{z})", t("prior, a standard Gaussian", "prior. 표준 Gaussian 분포")],
                ["p_\\theta(\\boldsymbol{x} \\mid \\boldsymbol{z})", t("new term: likelihood given by the decoder with the parameters θ", "새로 추가된 항. 파라미터가 θ인 decoder가 주는 likelihood")],
                ["p_\\theta(\\boldsymbol{x})", t("marginal likelihood of the data", "데이터의 marginal likelihood")],
            ]}/>
            <T en={<p>
                The integral has no closed form when the decoder is a neural network. Averaging <M x="p_\theta(\boldsymbol{x} \mid \boldsymbol{z})"/> over samples of the prior is unbiased but has a very large variance: for a given image almost all <M x="\boldsymbol{z}"/> contribute
                nearly nothing. In the model trained below with <M x="d = 2"/>, the standard deviation of <M x="\boldsymbol{z}"/> given an image is about 0.05, against 1 for the prior, and the ratio of the two volumes grows exponentially with <M x="d"/>. The samples must therefore come from a
                distribution that depends on <M x="\boldsymbol{x}"/>.
            </p>} ko={<p>
                Decoder가 신경망이면 이 적분은 닫힌 형태로 나타낼 수 없다. Prior의 sample에 대해 <M x="p_\theta(\boldsymbol{x} \mid \boldsymbol{z})"/>를 평균하는 추정은 unbiased이지만 variance가 매우 크다. 이미지 하나에 대해 대부분의{" "}
                <M x="\boldsymbol{z}"/>가 거의 기여하지 않기 때문이다. 아래에서 <M x="d = 2"/>로 학습한 모델에서 이미지가 주어졌을 때 <M x="\boldsymbol{z}"/>의 표준편차는 약 0.05이고 prior의 표준편차는 1이며, 두 부피의 비는 <M x="d"/>에 대해 지수적으로 커진다. 따라서{" "}
                <M x="\boldsymbol{x}"/>에 의존하는 분포에서 sample을 추출해야 한다.
            </p>}/>

            <h2>Evidence Lower Bound</h2>
            <T en={<p>
                The encoder is a second network with parameters <M x="\phi"/>. It outputs the parameters of a density <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x})"/> that approximates the posterior{" "}
                <M x="p_\theta(\boldsymbol{z} \mid \boldsymbol{x}) = p(\boldsymbol{z})\, p_\theta(\boldsymbol{x} \mid \boldsymbol{z}) / p_\theta(\boldsymbol{x})"/>. One network serves all images, so no separate optimization is needed for a new image. This is called amortized inference.
            </p>} ko={<p>
                Encoder는 파라미터가 <M x="\phi"/>인 둘째 network이다. 이 network는 posterior{" "}
                <M x="p_\theta(\boldsymbol{z} \mid \boldsymbol{x}) = p(\boldsymbol{z})\, p_\theta(\boldsymbol{x} \mid \boldsymbol{z}) / p_\theta(\boldsymbol{x})"/>를 근사하는 density <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x})"/>의 파라미터를 출력한다. 하나의 network를 모든 이미지에 쓰므로 새로운 이미지마다
                최적화를 따로 할 필요가 없다. 이를 amortized inference라 한다.
            </p>}/>
            <Theorem title={t("evidence lower bound and its gap", "evidence lower bound와 gap")}>
                <T en={<p>For every density <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x})"/> with finite divergences below,</p>}
                   ko={<p>아래의 divergence가 유한한 모든 density <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x})"/>에 대해 다음이 성립한다.</p>}/>
                <Equation x="\begin{gathered} \log p_\theta(\boldsymbol{x}) = \mathcal{L}(\theta, \phi; \boldsymbol{x}) + D_{\mathrm{KL}}\big(q_\phi(\boldsymbol{z} \mid \boldsymbol{x}) \,\Vert\, p_\theta(\boldsymbol{z} \mid \boldsymbol{x})\big), \\[4pt] \mathcal{L}(\theta, \phi; \boldsymbol{x}) = \mathbb{E}_{q_\phi(\boldsymbol{z} \mid \boldsymbol{x})}\big[\log p_\theta(\boldsymbol{x} \mid \boldsymbol{z})\big] - D_{\mathrm{KL}}\big(q_\phi(\boldsymbol{z} \mid \boldsymbol{x}) \,\Vert\, p(\boldsymbol{z})\big) \end{gathered}" terms={[
                    ["\\mathcal{L}", t("new term: evidence lower bound (ELBO)", "새로 추가된 항. evidence lower bound(ELBO)")],
                    ["q_\\phi(\\boldsymbol{z} \\mid \\boldsymbol{x})", t("new term: approximate posterior given by the encoder with the parameters φ", "새로 추가된 항. 파라미터가 φ인 encoder가 주는 approximate posterior")],
                    ["p_\\theta(\\boldsymbol{z} \\mid \\boldsymbol{x})", t("posterior of the model", "모델의 posterior")],
                    ["D_{\\mathrm{KL}}(q \\Vert p)", t("Kullback-Leibler divergence, the expectation of log q/p under q; it is never negative and 0 only for q = p", "KL divergence. q에 대한 log q/p의 기댓값이며, 음수가 아니고 q = p일 때만 0이다")],
                    ["p(\\boldsymbol{z}),\\, p_\\theta(\\boldsymbol{x} \\mid \\boldsymbol{z})", t("prior and decoder likelihood", "prior와 decoder의 likelihood")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Bayes' rule gives <M x="p_\theta(\boldsymbol{x}) = p(\boldsymbol{z})\, p_\theta(\boldsymbol{x} \mid \boldsymbol{z}) / p_\theta(\boldsymbol{z} \mid \boldsymbol{x})"/> for every <M x="\boldsymbol{z}"/>. The left side does not depend on <M x="\boldsymbol{z}"/>, so the
                    logarithm can be averaged over <M x="q_\phi"/>. Multiplying by <M x="q_\phi / q_\phi"/> separates the terms:
                </p>} ko={<p>
                    Bayes' rule에 의해 모든 <M x="\boldsymbol{z}"/>에서 <M x="p_\theta(\boldsymbol{x}) = p(\boldsymbol{z})\, p_\theta(\boldsymbol{x} \mid \boldsymbol{z}) / p_\theta(\boldsymbol{z} \mid \boldsymbol{x})"/>이다. 좌변은 <M x="\boldsymbol{z}"/>에 의존하지 않으므로
                    로그를 <M x="q_\phi"/>에 대해 평균할 수 있다. <M x="q_\phi / q_\phi"/>를 곱하면 항이 나누어진다.
                </p>}/>
                <Equation x="\log p_\theta(\boldsymbol{x}) = \mathbb{E}_{q_\phi}\!\left[ \log p_\theta(\boldsymbol{x} \mid \boldsymbol{z}) - \log \frac{q_\phi(\boldsymbol{z} \mid \boldsymbol{x})}{p(\boldsymbol{z})} + \log \frac{q_\phi(\boldsymbol{z} \mid \boldsymbol{x})}{p_\theta(\boldsymbol{z} \mid \boldsymbol{x})} \right]" terms={[
                    ["\\mathbb{E}_{q_\\phi}", t("expectation over z from the approximate posterior", "approximate posterior에서 추출한 z에 대한 기댓값")],
                    ["q_\\phi(\\boldsymbol{z} \\mid \\boldsymbol{x})", t("approximate posterior", "approximate posterior")],
                    ["p(\\boldsymbol{z}),\\, p_\\theta(\\boldsymbol{x} \\mid \\boldsymbol{z}),\\, p_\\theta(\\boldsymbol{z} \\mid \\boldsymbol{x})", t("prior, decoder likelihood and posterior", "prior, decoder의 likelihood, posterior")],
                ]}/>
                <T en={<p>
                    The expectations of the second and the third logarithm are the two divergences. Jensen's inequality gives <M x="-D_{\mathrm{KL}}(q \Vert p) = \mathbb{E}_q[\log p/q] \le \log \mathbb{E}_q[p/q] \le 0"/>, so <M x="\mathcal{L}"/> is a lower bound.
                </p>} ko={<p>
                    둘째와 셋째 로그의 기댓값이 두 divergence이다. Jensen's inequality에 의해 <M x="-D_{\mathrm{KL}}(q \Vert p) = \mathbb{E}_q[\log p/q] \le \log \mathbb{E}_q[p/q] \le 0"/>이므로 <M x="\mathcal{L}"/>은 lower bound이다.
                </p>}/>
            </Proof>
            <T en={<p>
                The first term of <M x="\mathcal{L}"/> is large if the decoder reconstructs the image from a sample of the encoder. The second keeps the encoder output close to the prior, so that samples of the prior lie where the decoder was trained. Since{" "}
                <M x="\log p_\theta(\boldsymbol{x})"/> does not depend on <M x="\phi"/>, maximizing <M x="\mathcal{L}"/> over <M x="\phi"/> minimizes the gap, the divergence of the encoder output from the posterior. Maximizing over <M x="\theta"/> has two effects. It increases
                the likelihood, but it also prefers models whose posterior the encoder can represent. The gap is therefore not only an error of inference. It changes the learned model.
            </p>} ko={<p>
                <M x="\mathcal{L}"/>의 첫째 항은 encoder의 sample에서 decoder가 이미지를 잘 복원할수록 크다. 둘째 항은 encoder의 출력을 prior에 가깝게 유지하여, prior의 sample이 decoder를 학습한 영역에 놓이게 한다.{" "}
                <M x="\log p_\theta(\boldsymbol{x})"/>는 <M x="\phi"/>에 의존하지 않으므로, <M x="\phi"/>에 대해 <M x="\mathcal{L}"/>을 최대화하면 gap, 즉 encoder의 출력과 posterior 사이의 divergence가 최소가 된다. <M x="\theta"/>에 대한 최대화는 두 가지로
                작용한다. Likelihood를 높이는 동시에, encoder가 표현할 수 있는 posterior를 갖는 모델을 선호한다. 따라서 gap은 inference의 오차에 그치지 않고 학습된 모델을 바꾼다.
            </p>}/>

            <h2>Gaussian Encoder</h2>
            <T en={<p>
                The usual choice is a Gaussian with diagonal covariance, <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x}) = \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))"/>, where the network outputs <M x="\boldsymbol{\mu}"/> and{" "}
                <M x="\log \boldsymbol{\sigma}^2"/>. The divergence from the prior then has a closed form.
            </p>} ko={<p>
                일반적으로 공분산이 대각행렬인 Gaussian <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x}) = \mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2))"/>를 쓰고, network는 <M x="\boldsymbol{\mu}"/>와{" "}
                <M x="\log \boldsymbol{\sigma}^2"/>을 출력한다. 이때 prior와의 divergence는 닫힌 형태로 나타난다.
            </p>}/>
            <Theorem title={t("divergence of a Gaussian from the prior", "Gaussian과 prior 사이의 divergence")}>
                <Equation x="D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol{\mu}, \operatorname{diag}(\boldsymbol{\sigma}^2)) \,\Vert\, \mathcal{N}(\boldsymbol{0}, I)\big) = \frac12 \sum_{j=1}^{d} \big( \mu_j^2 + \sigma_j^2 - 1 - \log \sigma_j^2 \big)" terms={[
                    ["\\mu_j, \\sigma_j", t("mean and standard deviation of latent dimension j, outputs of the encoder", "latent 차원 j의 평균과 표준편차. encoder의 출력")],
                    ["d", t("dimension of the latent space", "latent space의 차원")],
                ]}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    Both densities factorize, so the divergence is a sum over the dimensions. In one dimension <M x="\log q/p = -\tfrac12 \log \sigma^2 - (z - \mu)^2/(2\sigma^2) + z^2/2"/>. Under <M x="q"/>, <M x="\mathbb{E}[(z - \mu)^2] = \sigma^2"/> and{" "}
                    <M x="\mathbb{E}[z^2] = \mu^2 + \sigma^2"/>, which gives <M x="\tfrac12(-\log \sigma^2 - 1 + \mu^2 + \sigma^2)"/>.
                </p>} ko={<p>
                    두 density가 모두 차원별 곱으로 나누어지므로 divergence는 차원에 대한 합이다. 1차원에서 <M x="\log q/p = -\tfrac12 \log \sigma^2 - (z - \mu)^2/(2\sigma^2) + z^2/2"/>이다. <M x="q"/>에 대해{" "}
                    <M x="\mathbb{E}[(z - \mu)^2] = \sigma^2"/>, <M x="\mathbb{E}[z^2] = \mu^2 + \sigma^2"/>이므로 <M x="\tfrac12(-\log \sigma^2 - 1 + \mu^2 + \sigma^2)"/>을 얻는다.
                </p>}/>
            </Proof>
            <T en={<p>
                For <M x="\mu = 1"/> and <M x="\sigma = 0.1"/> the value is <M x="\tfrac12(1 + 0.01 - 1 + 4.605) = 2.308"/> nats. The mean contributes 0.5 and the width 1.808, so an accurate code is costly even at the center of the prior. For binary pixels the
                reconstruction term is the negative cross-entropy between the image and the pixel probabilities <M x="\pi_i(\boldsymbol{z})"/> of the decoder:
            </p>} ko={<p>
                <M x="\mu = 1"/>, <M x="\sigma = 0.1"/>이면 값은 <M x="\tfrac12(1 + 0.01 - 1 + 4.605) = 2.308"/> nat이다. 이 가운데 평균이 0.5, 폭이 1.808을 차지한다. 따라서 prior의 중심에서도 <M x="\boldsymbol{z}"/>를 정밀하게 정하려면 divergence가 커진다. Pixel이
                이진값이면 reconstruction 항은 이미지와 decoder가 출력한 pixel 확률 <M x="\pi_i(\boldsymbol{z})"/> 사이의 cross-entropy에 음의 부호를 붙인 것이다.
            </p>}/>
            <Equation x="\log p_\theta(\boldsymbol{x} \mid \boldsymbol{z}) = \sum_{i=1}^{D} \big[ x_i \log \pi_i(\boldsymbol{z}) + (1 - x_i) \log(1 - \pi_i(\boldsymbol{z})) \big]" terms={[
                ["x_i", t("pixel i, 0 or 1", "pixel i의 값. 0 또는 1")],
                ["\\pi_i(\\boldsymbol{z})", t("probability of xᵢ = 1, the sigmoid of output i of the decoder", "xᵢ = 1일 확률. decoder의 출력 i에 sigmoid를 적용한 값")],
                ["D", t("number of pixels, 784", "pixel의 수. 784")],
            ]}/>

            <h2>{t("Gradient of the Bound", "Bound의 gradient")}</h2>
            <T en={<p>
                The gradient with respect to <M x="\theta"/> can be moved inside the expectation and estimated with samples. For <M x="\phi"/> this is not possible directly, because <M x="\phi"/> determines the density over which the expectation is taken. Two estimators exist for{" "}
                <M x="\nabla_\phi\, \mathbb{E}_{q_\phi}[f(\boldsymbol{z})]"/>. The first differentiates the density, with <M x="\nabla q = q \nabla \log q"/>. The second writes the sample as a deterministic function of the parameters and of noise with a fixed
                distribution, which is called the reparameterization trick:
            </p>} ko={<p>
                <M x="\theta"/>에 대한 gradient는 기댓값 안으로 옮겨 sample로 추정할 수 있다. <M x="\phi"/>는 기댓값을 취하는 density 자체를 정하므로 그대로는 옮길 수 없다. <M x="\nabla_\phi\, \mathbb{E}_{q_\phi}[f(\boldsymbol{z})]"/>의 추정량은 두 가지이다. 첫째는{" "}
                <M x="\nabla q = q \nabla \log q"/>를 이용해 density를 미분한다. 둘째는 sample을 파라미터와 고정된 분포의 noise에 대한 deterministic 함수로 쓴다. 이를 reparameterization trick이라 한다.
            </p>}/>
            <Equation x="\begin{aligned} \nabla_\phi\, \mathbb{E}_{q_\phi}[f(\boldsymbol{z})] &= \mathbb{E}_{q_\phi}\big[ f(\boldsymbol{z})\, \nabla_\phi \log q_\phi(\boldsymbol{z} \mid \boldsymbol{x}) \big] \\ &= \mathbb{E}_{\boldsymbol{\epsilon}}\big[ \nabla_\phi f(\boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}) \big], \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\boldsymbol{0}, I) \end{aligned}" terms={[
                ["f", t("function whose expectation is maximized, here log p(x|z)", "기댓값을 최대화할 함수. 여기에서는 log p(x|z)")],
                ["\\nabla_\\phi \\log q_\\phi", t("new term: score function of the density with respect to its parameters", "새로 추가된 항. density의 파라미터에 대한 score function")],
                ["\\boldsymbol{\\epsilon}", t("new term: noise that does not depend on φ", "새로 추가된 항. φ에 의존하지 않는 noise")],
                ["\\boldsymbol{\\mu}, \\boldsymbol{\\sigma}", t("outputs of the encoder, functions of x and φ", "encoder의 출력. x와 φ의 함수")],
                ["\\odot", t("elementwise product", "원소별 곱")],
            ]}/>
            <T en={<p>
                The score-function estimator only needs the values of <M x="f"/>, so <M x="f"/> may be discontinuous and <M x="\boldsymbol{z}"/> discrete. The policy gradient in reinforcement learning is of this type. The reparameterized estimator needs the derivative of <M x="f"/>, which{" "}
                <PageLink slug="backpropagation">backpropagation</PageLink> through the decoder provides. Its advantage is the lower variance.
            </p>} ko={<p>
                Score-function estimator는 <M x="f"/>의 값만 필요로 하므로 <M x="f"/>가 불연속이거나 <M x="\boldsymbol{z}"/>가 이산 변수여도 된다. 강화학습의 policy gradient가 이 형태이다. Reparameterization을 쓰는 estimator에는 <M x="f"/>의 도함수가
                필요하며, 이는 decoder에 <PageLink slug="backpropagation">backpropagation</PageLink>을 적용하여 구한다. 장점은 variance가 작다는 것이다.
            </p>}/>
            <Example title={t("variance of the two estimators", "두 estimator의 variance")}>
                <T en={<p>
                    Let <M x="f(\boldsymbol{z}) = \lVert \boldsymbol{z} \rVert^2"/> and <M x="\boldsymbol{z} = \boldsymbol{\mu} + \boldsymbol{\epsilon}"/> in <M x="d"/> dimensions. The exact gradient with respect to <M x="\boldsymbol{\mu}"/> is <M x="2\boldsymbol{\mu}"/>. The
                    reparameterized estimate of component <M x="j"/> is <M x="2(\mu_j + \epsilon_j)"/>, and its variance is 4 for every <M x="d"/> and <M x="\boldsymbol{\mu}"/>. The score function is <M x="\boldsymbol{z} - \boldsymbol{\mu} = \boldsymbol{\epsilon}"/>, so the other estimate is{" "}
                    <M x="\lVert \boldsymbol{\mu} + \boldsymbol{\epsilon} \rVert^2 \epsilon_j"/>. In one dimension, the Gaussian moments <M x="\mathbb{E}\epsilon^2 = 1"/>, <M x="\mathbb{E}\epsilon^4 = 3"/> and <M x="\mathbb{E}\epsilon^6 = 15"/> give the second moment{" "}
                    <M x="\mathbb{E}[(\mu + \epsilon)^4 \epsilon^2] = \mu^4 + 18\mu^2 + 15"/>. Subtracting the squared mean <M x="4\mu^2"/> yields the variance <M x="\mu^4 + 14\mu^2 + 15"/>, which is 30 for <M x="\mu = 1"/>. At{" "}
                    <M x="\boldsymbol{\mu} = \boldsymbol{0}"/> the variance is <M x="\mathbb{E}[\lVert \boldsymbol{\epsilon} \rVert^4 \epsilon_j^2] = (d + 2)(d + 4)"/>, for example 168 for <M x="d = 10"/>. With 100,000 samples the measured variances were 4.02 and 30.9 in the first case, and 4.00 and 169.0 in the second.
                </p>} ko={<p>
                    <M x="d"/>차원에서 <M x="f(\boldsymbol{z}) = \lVert \boldsymbol{z} \rVert^2"/>, <M x="\boldsymbol{z} = \boldsymbol{\mu} + \boldsymbol{\epsilon}"/>이라 하자. <M x="\boldsymbol{\mu}"/>에 대한 정확한 gradient는 <M x="2\boldsymbol{\mu}"/>이다.
                    Reparameterization으로 구한 성분 <M x="j"/>의 추정값은 <M x="2(\mu_j + \epsilon_j)"/>이고, variance는 <M x="d"/>와 <M x="\boldsymbol{\mu}"/>에 관계없이 4이다. Score function은{" "}
                    <M x="\boldsymbol{z} - \boldsymbol{\mu} = \boldsymbol{\epsilon}"/>이므로 다른 추정값은 <M x="\lVert \boldsymbol{\mu} + \boldsymbol{\epsilon} \rVert^2 \epsilon_j"/>이다. 1차원에서 Gaussian의 moment <M x="\mathbb{E}\epsilon^2 = 1"/>,{" "}
                    <M x="\mathbb{E}\epsilon^4 = 3"/>, <M x="\mathbb{E}\epsilon^6 = 15"/>를 쓰면 second moment는 <M x="\mathbb{E}[(\mu + \epsilon)^4 \epsilon^2] = \mu^4 + 18\mu^2 + 15"/>이다. 평균의 제곱 <M x="4\mu^2"/>을 빼면 variance는{" "}
                    <M x="\mu^4 + 14\mu^2 + 15"/>이고, <M x="\mu = 1"/>에서 30이다. <M x="\boldsymbol{\mu} = \boldsymbol{0}"/>에서는 <M x="\mathbb{E}[\lVert \boldsymbol{\epsilon} \rVert^4 \epsilon_j^2] = (d + 2)(d + 4)"/>이며, <M x="d = 10"/>이면
                    168이다. Sample 100,000개로 측정한 variance는 첫째 경우에 4.02과 30.9, 둘째 경우에 4.00과 169.0이었다.
                </p>}/>
            </Example>

            <h2>Posterior Collapse</h2>
            <T en={<p>
                The bound can be maximal although a latent variable carries no information. If <M x="q_\phi(z_j \mid \boldsymbol{x}) = p(z_j)"/> for all <M x="\boldsymbol{x}"/>, its divergence is 0 and the decoder ignores <M x="z_j"/>. This is called posterior collapse. The linear model shows when this
                is the optimum and not a failure of the optimizer (Lucas et al., 2019). The theorem includes a factor <M x="\beta"/> of the divergence, which is the objective of the <M x="\beta"/>-VAE (Higgins et al., 2017). <M x="\beta = 1"/> is the bound itself.
            </p>} ko={<p>
                Latent variable이 아무 정보를 담지 않아도 bound가 최대일 수 있다. 모든 <M x="\boldsymbol{x}"/>에서 <M x="q_\phi(z_j \mid \boldsymbol{x}) = p(z_j)"/>이면 divergence가 0이고 decoder는 <M x="z_j"/>를 무시한다. 이를 posterior collapse라 한다. 선형 모델을
                분석하면 이것이 optimizer의 실패가 아니라 최적해가 되는 조건을 알 수 있다(Lucas et al., 2019). 정리에서는 divergence에 계수 <M x="\beta"/>를 곱한다. 이는 <M x="\beta"/>-VAE의 목적 함수이고(Higgins et al., 2017), <M x="\beta = 1"/>이면 원래의 bound이다.
            </p>}/>
            <Theorem title={t("collapse of a latent dimension in the linear case", "선형 모델에서 latent 차원의 collapse")}>
                <T en={<p>
                    Let <M x="x"/> be a data direction with mean 0 and variance <M x="\lambda"/>, let the decoder be <M x="\mathcal{N}(wz, s^2)"/> with fixed <M x="s^2"/>, and let the encoder be <M x="\mathcal{N}(vx, \sigma^2)"/>. The average of the objective over the data
                    is maximal for
                </p>} ko={<p>
                    데이터의 한 방향 <M x="x"/>의 평균이 0, 분산이 <M x="\lambda"/>이고, decoder가 <M x="s^2"/>이 고정된 <M x="\mathcal{N}(wz, s^2)"/>, encoder가 <M x="\mathcal{N}(vx, \sigma^2)"/>이라 하자. 데이터에 대한 목적 함수의 평균은 다음에서 최대이다.
                </p>}/>
                <Equation x="\begin{gathered} w^2 = \max(\lambda - \beta s^2,\, 0), \qquad v = \frac{w}{w^2 + \beta s^2}, \\[4pt] \sigma^2 = \frac{\beta s^2}{w^2 + \beta s^2}, \qquad D_{\mathrm{KL}} = \tfrac12 \log \max\!\Big( \frac{\lambda}{\beta s^2},\, 1 \Big) \end{gathered}" terms={[
                    ["\\lambda", t("variance of the data along the direction", "이 방향에서 데이터의 분산")],
                    ["s^2", t("variance of the decoder distribution", "decoder 분포의 분산")],
                    ["\\beta", t("new term: weight of the divergence in the objective", "새로 추가된 항. 목적 함수에서 divergence의 weight")],
                    ["w, v", t("weights of the decoder and the encoder", "decoder와 encoder의 weight")],
                    ["\\sigma^2", t("variance of the encoder distribution", "encoder 분포의 분산")],
                    ["D_{\\mathrm{KL}}", t("divergence from the prior, averaged over the data", "데이터에 대해 평균한 prior와의 divergence")],
                ]}/>
                <T en={<p>The latent variable collapses exactly if <M x="\lambda \le \beta s^2"/>.</p>} ko={<p><M x="\lambda \le \beta s^2"/>은 latent variable이 collapse할 필요충분조건이다.</p>}/>
            </Theorem>
            <Proof>
                <T en={<p>
                    For fixed <M x="w"/> and <M x="x"/>, the objective <M x="\mathbb{E}_q[-(x - wz)^2/(2s^2)] - \beta D_{\mathrm{KL}}(q \Vert p)"/> equals <M x="\beta \log Z(x) - \beta D_{\mathrm{KL}}(q \Vert q^*)"/>, where{" "}
                    <M x="q^*(z) = p(z)\, e^{-(x - wz)^2/(2\beta s^2)} / Z(x)"/>. The optimum is <M x="q = q^*"/>. This is the posterior for the noise variance <M x="\beta s^2"/>, a Gaussian with precision <M x="1 + w^2/(\beta s^2)"/> and mean{" "}
                    <M x="wx/(w^2 + \beta s^2)"/>, which gives <M x="v"/> and <M x="\sigma^2"/>. Up to a constant factor, <M x="Z(x)"/> is the density of <M x="\mathcal{N}(0, T)"/> with <M x="T = w^2 + \beta s^2"/>. Averaging over the data leaves
                </p>} ko={<p>
                    <M x="w"/>와 <M x="x"/>를 고정하면 목적 함수 <M x="\mathbb{E}_q[-(x - wz)^2/(2s^2)] - \beta D_{\mathrm{KL}}(q \Vert p)"/>는 <M x="\beta \log Z(x) - \beta D_{\mathrm{KL}}(q \Vert q^*)"/>와 같다. 여기에서{" "}
                    <M x="q^*(z) = p(z)\, e^{-(x - wz)^2/(2\beta s^2)} / Z(x)"/>이다. 따라서 최적해는 <M x="q = q^*"/>이다. 이는 noise의 분산이 <M x="\beta s^2"/>일 때의 posterior로, precision이 <M x="1 + w^2/(\beta s^2)"/>, 평균이{" "}
                    <M x="wx/(w^2 + \beta s^2)"/>인 Gaussian이며, 여기에서 <M x="v"/>와 <M x="\sigma^2"/>을 얻는다. <M x="Z(x)"/>는 상수배를 제외하면 <M x="T = w^2 + \beta s^2"/>인 <M x="\mathcal{N}(0, T)"/>의 density이다. 데이터에 대해 평균하면 다음이 남는다.
                </p>}/>
                <Equation x="\beta\, \mathbb{E}_x[\log Z(x)] = -\frac{\beta}{2} \Big( \log T + \frac{\lambda}{T} \Big) + \text{const}, \qquad T = w^2 + \beta s^2 \ge \beta s^2" terms={[
                    ["Z(x)", t("normalizing constant of the optimal encoder density", "최적 encoder density의 정규화 상수")],
                    ["T", t("variance that the model assigns to the data for the noise variance βs²", "noise의 분산이 βs²일 때 모델이 데이터에 부여하는 분산")],
                    ["\\lambda, \\beta, s^2, w", t("data variance, weight of the divergence, decoder variance and decoder weight", "데이터의 분산, divergence의 weight, decoder의 분산과 weight")],
                ]}/>
                <T en={<p>
                    The derivative with respect to <M x="T"/> is <M x="-\tfrac{\beta}{2}(T - \lambda)/T^2"/>. The function increases for <M x="T < \lambda"/> and decreases beyond, so the maximum is at <M x="T = \max(\lambda, \beta s^2)"/>. For{" "}
                    <M x="w \ne 0"/> this means <M x="T = \lambda"/>, hence <M x="v^2\lambda + \sigma^2 = 1"/>, and the theorem on Gaussians gives the averaged divergence{" "}
                    <M x="\tfrac12(v^2 \lambda + \sigma^2 - 1 - \log \sigma^2) = \tfrac12 \log(\lambda / (\beta s^2))"/>. For <M x="w = 0"/> it is 0.
                </p>} ko={<p>
                    <M x="T"/>에 대한 도함수는 <M x="-\tfrac{\beta}{2}(T - \lambda)/T^2"/>이다. 함수는 <M x="T < \lambda"/>에서 증가하고 그보다 크면 감소하므로 <M x="T = \max(\lambda, \beta s^2)"/>에서 최대이다. <M x="w \ne 0"/>이면{" "}
                    <M x="T = \lambda"/>이고 <M x="v^2\lambda + \sigma^2 = 1"/>이므로, Gaussian에 대한 정리에서 평균 divergence{" "}
                    <M x="\tfrac12(v^2 \lambda + \sigma^2 - 1 - \log \sigma^2) = \tfrac12 \log(\lambda / (\beta s^2))"/>를 얻는다. <M x="w = 0"/>이면 divergence는 0이다.
                </p>}/>
            </Proof>
            <T en={<p>
                With <M x="\lambda = 2"/> and <M x="s^2 = 0.5"/>, the optimum for <M x="\beta = 1"/> is <M x="w = 1.225"/>, <M x="v = 0.612"/>, <M x="\sigma^2 = 0.25"/> and a divergence of 0.693 nats. For <M x="\beta = 2"/> it is <M x="w = 1"/>,{" "}
                <M x="v = 0.5"/>, <M x="\sigma^2 = 0.5"/> and 0.347 nats. For <M x="\beta \ge 4"/> the variable is unused. For data with several directions, the same analysis applies to each principal component, and only those with a variance above <M x="\beta s^2"/> are
                kept. The parameter <M x="\beta"/> and the decoder variance <M x="s^2"/> act through their product. A large assumed noise causes the same collapse as a large <M x="\beta"/>.
            </p>} ko={<p>
                <M x="\lambda = 2"/>, <M x="s^2 = 0.5"/>일 때 <M x="\beta = 1"/>의 최적해는 <M x="w = 1.225"/>, <M x="v = 0.612"/>, <M x="\sigma^2 = 0.25"/>이고 divergence는 0.693 nat이다. <M x="\beta = 2"/>이면 <M x="w = 1"/>, <M x="v = 0.5"/>,{" "}
                <M x="\sigma^2 = 0.5"/>, 0.347 nat이다. <M x="\beta \ge 4"/>이면 이 변수를 쓰지 않는다. 데이터에 방향이 여러 개 있으면 principal component마다 같은 분석이 성립하고, 분산이 <M x="\beta s^2"/>보다 큰 것만 유지된다. <M x="\beta"/>와 decoder의
                분산 <M x="s^2"/>은 두 값의 곱으로 작용한다. 즉 noise를 크게 가정하면 <M x="\beta"/>가 클 때와 같은 collapse가 일어난다.
            </p>}/>
            <T en={<p>
                Collapse has a second cause that the linear model does not show. If the decoder can model <M x="\boldsymbol{x}"/> without <M x="\boldsymbol{z}"/>, as an autoregressive decoder can, information in <M x="\boldsymbol{z}"/> increases the divergence and does not improve the reconstruction.
                Alemi et al. (2018) describe the trade-off by two numbers, the rate <M x="\mathbb{E}\, D_{\mathrm{KL}}(q \Vert p)"/> and the distortion <M x="-\mathbb{E}\, \mathbb{E}_q[\log p_\theta(\boldsymbol{x} \mid \boldsymbol{z})]"/>. Models with the same bound can differ in the
                rate, and <M x="\beta"/> selects a point on the curve of optimal pairs.
            </p>} ko={<p>
                Collapse에는 선형 모델에서 나타나지 않는 둘째 원인이 있다. Autoregressive decoder처럼 <M x="\boldsymbol{z}"/> 없이도 <M x="\boldsymbol{x}"/>를 잘 표현하는 decoder를 쓰면, <M x="\boldsymbol{z}"/>에 정보를 담을 때 divergence는 늘지만 reconstruction은 나아지지
                않는다. Alemi et al.(2018)은 이 trade-off를 두 값, 즉 rate <M x="\mathbb{E}\, D_{\mathrm{KL}}(q \Vert p)"/>와 distortion <M x="-\mathbb{E}\, \mathbb{E}_q[\log p_\theta(\boldsymbol{x} \mid \boldsymbol{z})]"/>으로 나타낸다. Bound가 같은 모델도 rate는
                다를 수 있으며, <M x="\beta"/>는 최적인 두 값의 쌍이 이루는 곡선에서 한 점을 정한다.
            </p>}/>

            <Algorithm code={`def train_step(x, θ, φ):
    x ← bernoulli(x)                              # 1
    μ, log σ² ← encoder(x; φ)
    ε ~ N(0, I)
    z ← μ + exp(log σ² / 2) · ε                   # 2
    l ← decoder(z; θ)
    fit ← Σ_i x_i · l_i - log(1 + exp(l_i))       # 3
    kl ← ½ Σ_j (μ_j² + exp(log σ²_j) - 1 - log σ²_j)
    θ, φ ← adam(θ, φ, ∇(β · kl - fit))

def generate(θ):
    z ~ N(0, I)
    return bernoulli(sigmoid(decoder(z; θ)))      # 4`} steps={[
                {en: <>MNIST pixels lie between 0 and 1. They are used as probabilities, and a new binary image is drawn in every epoch. The likelihood of the model is defined for binary values.</>,
                    ko: <>MNIST의 pixel은 0과 1 사이의 값이다. 이를 확률로 보고 epoch마다 새로운 이진 이미지를 추출한다. 모델의 likelihood는 이진값에 대해 정의되어 있다.</>},
                {en: <>One sample per image is used, because the gradient is averaged over the batch. The network outputs <M x="\log \sigma^2"/>, so the variance is positive without a constraint.</>,
                    ko: <>Gradient를 batch에 대해 평균하므로 이미지마다 sample을 하나만 쓴다. Network가 <M x="\log \sigma^2"/>을 출력하므로 제약을 두지 않아도 분산이 양수이다.</>},
                {en: <>The logarithm is evaluated as <M x="\max(l, 0) + \log(1 + e^{-|l|})"/>, which does not overflow. A step costs one forward and one backward pass through both networks.</>,
                    ko: <>로그는 overflow가 없는 <M x="\max(l, 0) + \log(1 + e^{-|l|})"/>으로 계산한다. Step 하나의 비용은 두 network의 forward pass와 backward pass 한 번씩이다.</>},
                {en: <>The encoder is not used for generation. Figures usually show the probabilities instead of a binary sample.</>,
                    ko: <>생성할 때는 encoder를 쓰지 않는다. 그림에는 보통 이진 sample 대신 확률을 표시한다.</>},
            ]}/>

            <h2>Demo</h2>
            <T en={<p>
                Encoder and decoder have two hidden layers of 64 tanh units, and the latent space has two dimensions. Three models were trained on the 60,000 MNIST training images for 30 epochs with Adam, batch size 128 and a learning rate that decreases from 0.002 to 0 (seed 0). Training one model
                took about one minute on two CPU threads. In two dimensions the integral of <M x="p_\theta(\boldsymbol{x})"/> can be computed by summation over a grid with the spacing 0.04 on <M x="[-4, 4]^2"/>, so the figure displays the gap of the bound.
            </p>} ko={<p>
                Encoder와 decoder는 각각 tanh unit 64개로 된 hidden layer 두 개를 가지며, latent space는 2차원이다. 세 모델을 MNIST 학습 이미지 60,000장으로 30 epoch 동안 학습했다. Adam을 쓰고 batch size는 128이며 learning rate는 0.002에서 0으로 줄어든다(seed 0). 모델 하나의
                학습에는 CPU thread 두 개로 약 1분이 걸렸다. 2차원에서는 <M x="p_\theta(\boldsymbol{x})"/>의 적분을 <M x="[-4, 4]^2"/> 위에 간격 0.04로 놓은 grid의 합으로 계산할 수 있으므로, 그림에 bound의 gap을 표시한다.
            </p>}/>
            <VaeLab/>
            <table>
                <caption>{t("Table 1. Terms of the bound in nats, averaged over the first 1,000 MNIST test images after conversion to binary pixels. The last column is the share of these images whose nearest neighbor among the encoder means has the same class", "표 1. Bound의 각 항(nat). 이진 pixel로 바꾼 MNIST 시험 이미지의 처음 1,000장에 대한 평균이다. 마지막 열은 encoder의 평균 가운데 가장 가까운 이웃의 class가 같은 이미지의 비율이다")}</caption>
                <thead><tr><th><M x="\beta"/></th><th>{t("reconstruction", "reconstruction")}</th><th>{t("KL of the two dimensions", "두 차원의 KL")}</th><th>ELBO</th><th><M x="\log p_\theta(\boldsymbol{x})"/></th><th>{t("gap", "gap")}</th><th>{t("same class", "같은 class")}</th></tr></thead>
                <tbody>
                    {[["1", "−139.54", "2.97 + 2.96", "−145.46", "−141.64", "3.83", "63.9%"], ["4", "−145.45", "2.55 + 1.44", "−149.45", "−145.15", "4.30", "58.1%"], ["16", "−184.97", "0.00 + 0.70", "−185.66", "−178.42", "7.25", "33.3%"],
                    ].map(([k, ...v]) => <tr key={k}><th>{k}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                A larger <M x="\beta"/> lowers the divergence and the reconstruction term. For <M x="\beta = 16"/>, the first dimension has collapsed: the encoder outputs the prior for every image, and the classes lie on one line. The gap grows with <M x="\beta"/>, because the encoder is then trained
                for the tempered density <M x="q^*(\boldsymbol{z}) \propto p(\boldsymbol{z})\, p_\theta(\boldsymbol{x} \mid \boldsymbol{z})^{1/\beta}"/>, which is wider than the posterior. The gap of 3.83 nats for <M x="\beta = 1"/> includes the restriction to a Gaussian with diagonal covariance and the error of
                an encoder that serves all images. It is concentrated on few images. The median is 1.18 nats, and the 7.1% of the images with a gap above 10 nats contribute 56% of the average.
            </p>} ko={<p>
                <M x="\beta"/>가 커지면 divergence와 reconstruction 항이 모두 작아진다. <M x="\beta = 16"/>에서는 첫째 차원이 collapse했다. Encoder는 모든 이미지에 대해 이 차원에서 prior를 출력하고, class들은 한 직선 위에 놓인다. <M x="\beta"/>가 크면 encoder의 학습 목표가 posterior보다 폭이 넓은 density{" "}
                <M x="q^*(\boldsymbol{z}) \propto p(\boldsymbol{z})\, p_\theta(\boldsymbol{x} \mid \boldsymbol{z})^{1/\beta}"/>이므로 gap도 커진다. <M x="\beta = 1"/>일 때의 gap 3.83 nat에는 공분산이 대각행렬인 Gaussian으로 제한한 데 따른 차이와, encoder 하나가 모든 이미지를 처리하는 데 따른 오차가
                포함된다. Gap은 소수의 이미지에 집중되어 있다. Median은 1.18 nat이고, gap이 10 nat보다 큰 7.1%의 이미지가 평균의 56%를 차지한다.
            </p>}/>
            <table>
                <caption>{t("Table 2. Training for 10 epochs with 2 and with 16 latent dimensions. Objective: reconstruction minus β times the divergence, on the images of Table 1 with one sample per image", "표 2. Latent 차원이 2개일 때와 16개일 때 10 epoch 동안 학습한 결과. 목적 함수는 reconstruction에서 divergence의 β배를 뺀 값이며, 표 1의 이미지에서 이미지마다 sample 하나로 계산했다")}</caption>
                <thead><tr><th><M x="\beta"/></th><th><M x="d"/></th><th>{t("objective", "목적 함수")}</th><th>{t("KL of the dimensions above 0.01 nats", "0.01 nat보다 큰 차원의 KL")}</th></tr></thead>
                <tbody>
                    {[["1", "2", "−153.4", "2.68, 2.55"], ["1", "16", "−135.9", "2.16, 1.97, 1.82, 1.80, 1.64"], ["4", "2", "−177.7", "2.16, 0.03"], ["4", "16", "−179.6", "1.99"], ["16", "2", "−196.1", "0.46"], ["16", "16", "−198.7", "0.13, 0.04"],
                    ].map(([b, d, ...v]) => <tr key={b + d}><th>{b}</th><th>{d}</th>{v.map((x, i) => <td key={i}>{x}</td>)}</tr>)}
                </tbody>
            </table>
            <T en={<p>
                With 16 dimensions and <M x="\beta = 1"/>, eleven dimensions have a divergence of less than 0.01 nats. The other rows show that collapse is not always the optimum. A model with 16 dimensions contains the model with 2 dimensions, so its optimum is at least as good. For{" "}
                <M x="\beta = 4"/> and <M x="\beta = 16"/> training nevertheless ends at a lower value. With two dimensions and <M x="\beta = 4"/>, the second dimension is almost unused after 10 epochs, whereas both are used after the 30 epochs of Table 1, where the objective is −161.5. Early in training the decoder cannot
                yet use <M x="\boldsymbol{z}"/>, and the divergence removes the information before it does. Bowman et al. (2016) therefore increase the weight of the divergence gradually from 0.
            </p>} ko={<p>
                차원이 16개이고 <M x="\beta = 1"/>이면 차원 11개의 divergence가 0.01 nat보다 작다. 나머지 행은 collapse가 항상 최적해인 것은 아님을 보여 준다. 16차원 모델은 2차원 모델을 포함하므로 최적값은 2차원 모델보다 나쁠 수 없다. 그러나 <M x="\beta = 4"/>와 <M x="\beta = 16"/>에서 학습 결과는 더 낮은 값에서
                끝난다. 차원이 2개이고 <M x="\beta = 4"/>일 때, 10 epoch 뒤에는 둘째 차원을 거의 쓰지 않지만 표 1과 같이 30 epoch 동안 학습하면 두 차원을 모두 쓰며 목적 함수는 −161.5이다. 학습 초기에는 decoder가 아직 <M x="\boldsymbol{z}"/>를 이용하지 못하므로, decoder가 이를 이용하기 전에 divergence 항이 정보를
                제거한다. 그래서 Bowman et al.(2016)은 divergence의 weight를 0에서 시작하여 점차 키운다.
            </p>}/>

            <h2>{t("Limitations", "한계")}</h2>
            <T en={<ul>
                <li><strong>Blurred samples.</strong> With independent pixels given <M x="\boldsymbol{z}"/>, all variation that <M x="\boldsymbol{z}"/> does not explain is averaged. The decoder outputs the mean image of all inputs with similar codes. A <PageLink slug="diffusion">diffusion model</PageLink> replaces the single step from noise to data by many steps.</li>
                <li><strong>Form of the encoder.</strong> A Gaussian with diagonal covariance cannot represent a posterior with several modes or with correlated dimensions. The importance-weighted bound of Burda et al. (2016) with <M x="K"/> samples is at least as tight and approaches <M x="\log p_\theta(\boldsymbol{x})"/> for <M x="K \to \infty"/>.</li>
                <li><strong>Prior and aggregate posterior.</strong> The average of <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x})"/> over the data differs from the prior. Where the prior has mass but no training image was encoded, nothing constrains the decoder output. These are the low regions of the surface in Figure 1.</li>
                <li><strong>Interpretation of the dimensions.</strong> The prior is invariant to rotations of <M x="\boldsymbol{z}"/>. A larger <M x="\beta"/> can favor dimensions that correspond to separate factors of variation (Higgins et al., 2017), but the bound does not guarantee it.</li>
                <li><strong>Value of the bound.</strong> The bound measures the density of the data, not the quality of samples. Its value also depends on the treatment of the pixels. Values for binary and for continuous pixels cannot be compared.</li>
            </ul>} ko={<ul>
                <li><strong>흐린 sample.</strong> <M x="\boldsymbol{z}"/>가 주어졌을 때 pixel이 서로 독립이라고 가정하므로, <M x="\boldsymbol{z}"/>가 설명하지 못하는 변화는 모두 평균된다. Decoder는 비슷한 <M x="\boldsymbol{z}"/>로 encode되는 입력들의 평균 이미지를 출력한다. <PageLink slug="diffusion">Diffusion model</PageLink>은 noise를 데이터로 바꾸는 한 단계를 여러 단계로 나눈다.</li>
                <li><strong>Encoder의 형태.</strong> 공분산이 대각행렬인 Gaussian은 mode가 여러 개이거나 차원 사이에 상관관계가 있는 posterior를 표현할 수 없다. Sample <M x="K"/>개를 쓰는 Burda et al.(2016)의 importance-weighted bound는 원래의 bound보다 작지 않으며, <M x="K \to \infty"/>이면 <M x="\log p_\theta(\boldsymbol{x})"/>에 가까워진다.</li>
                <li><strong>Prior와 aggregate posterior.</strong> <M x="q_\phi(\boldsymbol{z} \mid \boldsymbol{x})"/>를 데이터에 대해 평균한 분포는 prior와 다르다. Prior의 확률은 있지만 학습 이미지가 encode되지 않은 곳에서는 decoder의 출력을 제한하는 것이 없다. 그림 1의 곡면에서 낮은 부분이 이런 곳이다.</li>
                <li><strong>차원의 해석.</strong> Prior는 <M x="\boldsymbol{z}"/>의 회전에 대해 불변이다. <M x="\beta"/>를 키우면 각 차원이 서로 다른 변화 요인에 대응할 수 있지만(Higgins et al., 2017), bound가 이를 보장하지는 않는다.</li>
                <li><strong>Bound의 값.</strong> Bound는 데이터의 density를 재는 값이며 sample의 품질을 나타내지 않는다. 값은 pixel을 다루는 방식에도 의존하므로, 이진 pixel에 대한 값과 연속 pixel에 대한 값은 비교할 수 없다.</li>
            </ul>}/>

            <h2>Implementation</h2>
            <Source files={[
                {path: "python/ai/generative/vae.py", code: python}, {path: "python/ai/generative/train_vae.py", code: training}, {path: "document/src/engine/vae.ts", code: typescript},
            ]}/>

            <h2>References</h2>
            <ul>
                <li>D. P. Kingma, M. Welling, <a href="https://arxiv.org/abs/1312.6114">Auto-Encoding Variational Bayes</a>, 2013.</li>
                <li>D. J. Rezende, S. Mohamed, D. Wierstra, <a href="https://arxiv.org/abs/1401.4082">Stochastic Backpropagation and Approximate Inference in Deep Generative Models</a>, ICML, 2014.</li>
                <li>Y. Burda, R. Grosse, R. Salakhutdinov, <a href="https://arxiv.org/abs/1509.00519">Importance Weighted Autoencoders</a>, ICLR, 2016.</li>
                <li>S. R. Bowman, L. Vilnis, O. Vinyals, A. M. Dai, R. Jozefowicz, S. Bengio, <a href="https://arxiv.org/abs/1511.06349">Generating Sentences from a Continuous Space</a>, CoNLL, 2016.</li>
                <li>I. Higgins, L. Matthey, A. Pal, C. Burgess, X. Glorot, et al., <a href="https://mlanthology.org/iclr/2017/higgins2017iclr-beta">beta-VAE: Learning Basic Visual Concepts with a Constrained Variational Framework</a>, ICLR, 2017.</li>
                <li>A. A. Alemi, B. Poole, I. Fischer, J. V. Dillon, R. A. Saurous, K. Murphy, <a href="https://arxiv.org/abs/1711.00464">Fixing a Broken ELBO</a>, ICML, 2018.</li>
                <li>J. Lucas, G. Tucker, R. Grosse, M. Norouzi, <a href="https://arxiv.org/abs/1911.02469">Don't Blame the ELBO! A Linear VAE Perspective on Posterior Collapse</a>, NeurIPS, 2019.</li>
            </ul>
        </>
    )
}

export default Vae
