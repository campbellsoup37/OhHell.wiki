# AI Strategy Modules

Every robot player has an attached _strategy module_ that it consults for all bidding and playing decisions. More concretely, the strategy module is an object whose class extends the abstract class `AiStrategyModule` and (at least) overrides the functions `makeBid()` and `makePlay()`. These functions are allowed to collect and process information about the game and must execute a bid or card play, respectively, on behalf of the player. The intention is for the strategy module to contain _all_ logic relevant to that strategy, making it relatively easy to implement different strategies and test them out, potentially against each other.

Part of my goal for this Oh Hell project is for everything to be done from scratch. So, all of the machine learning is in the Java. General machine learning tools, including neural network models, layers, vectors, matrices, activation functions, loss functions, and some other things like decision trees, bagging models, and gradient boosting models can be found in the `ml` package. Code that uses these tools for training AI can be found in the `aiworkshop` package, and the strategy modules themselves can be found in their own packages (e.g., the OI module is in `strategyOI`).

## OI module

### Overview
Currently, the default (and most successful) strategy module is the OI module (stands for Overall-Immediate). A high level explanation of the underlying approach to bidding and playing is:

1. always bid the number that will maximize the expected points, and
2. always play the card that will maximize the probability of making the bid.

The strategy module tries to accomplish these tasks by estimating and utilizing the following probabilities.

* Given a card <img src="https://render.githubusercontent.com/render/math?math=c">, define the _overall value_ of <img src="https://render.githubusercontent.com/render/math?math=c">, denoted <img src="https://render.githubusercontent.com/render/math?math=p_O(c)">, to be the probability that <img src="https://render.githubusercontent.com/render/math?math=c"> will win a trick at some point in the remainder of the round.
* Given a card <img src="https://render.githubusercontent.com/render/math?math=c">, define the _immediate value_ of <img src="https://render.githubusercontent.com/render/math?math=c">, denoted <img src="https://render.githubusercontent.com/render/math?math=p_I(c)">, to be the probability that <img src="https://render.githubusercontent.com/render/math?math=c"> will win the current trick.

Note that there are more conditions on these probabilities, i.e., <img src="https://render.githubusercontent.com/render/math?math=p_O"> and <img src="https://render.githubusercontent.com/render/math?math=p_I"> take more inputs than just the card <img src="https://render.githubusercontent.com/render/math?math=c">. For instance, it is important what the other players' bids are, what cards have already been played, what the trump suit is, etc. The strategy module estimates overall and immediate values with neural networks, as described in the next section. But, to finish off the overview, I'll now describe how the overall and immediate values of cards can be used to estimate the quantities relevant in (1) and (2).

Suppose our hand has cards 
<p align="center">
<img src="https://render.githubusercontent.com/render/math?math=H=\{c_1, c_2, \dots, c_h\}">.
</p> 
Consider some subset <img src="https://render.githubusercontent.com/render/math?math=S"> of <img src="https://render.githubusercontent.com/render/math?math=H"> of size <img src="https://render.githubusercontent.com/render/math?math=s">. The probability that the cards in <img src="https://render.githubusercontent.com/render/math?math=S"> all win tricks at some point in the round and the cards not in <img src="https://render.githubusercontent.com/render/math?math=S"> all lose tricks is
<p align="center" />
<p align="center">
<img src="https://render.githubusercontent.com/render/math?math=q(H,S)=\prod_{c \in S} p_O(c) \cdot \prod_{c \in H \setminus S} (1-p_O(c))">,
</p>
where <img src="https://render.githubusercontent.com/render/math?math=c \in S"> means the product is over all cards <img src="https://render.githubusercontent.com/render/math?math=c"> in <img src="https://render.githubusercontent.com/render/math?math=S"> and <img src="https://render.githubusercontent.com/render/math?math=H \setminus S"> means the cards in <img src="https://render.githubusercontent.com/render/math?math=H"> not in <img src="https://render.githubusercontent.com/render/math?math=S"> (note that this assumes the events are independent, which in reality is almost certainly false, but it is a good enough approximation). Going further, given a number <img src="https://render.githubusercontent.com/render/math?math=s">, the probability <img src="https://render.githubusercontent.com/render/math?math=q(H,s)"> that we will make exactly <img src="https://render.githubusercontent.com/render/math?math=s"> tricks is the product of the numbers <img src="https://render.githubusercontent.com/render/math?math=q(H,S)">, where <img src="https://render.githubusercontent.com/render/math?math=S"> ranges over subsets of size <img src="https://render.githubusercontent.com/render/math?math=s">.

1. Suppose it's our turn to bid. Given a number <img src="https://render.githubusercontent.com/render/math?math=b">, the expected number of points we will make by bidding <img src="https://render.githubusercontent.com/render/math?math=b"> is
<p align="center">
<img src="https://render.githubusercontent.com/render/math?math=\sum_{s=0}^h q(H,s) \cdot Pts(b,s)">,
</p>
where <img src="https://render.githubusercontent.com/render/math?math=Pts(b,s)"> denotes the number of points gotten by bidding <img src="https://render.githubusercontent.com/render/math?math=b"> and taking <img src="https://render.githubusercontent.com/render/math?math=s"> tricks.

2. Suppose it's out turn to play a card and that we still want <img src="https://render.githubusercontent.com/render/math?math=w"> tricks. Given a card <img src="https://render.githubusercontent.com/render/math?math=c"> in our hand <img src="https://render.githubusercontent.com/render/math?math=H">, the probability we will make exactly <img src="https://render.githubusercontent.com/render/math?math=w"> tricks from now until the end of the round if we play <img src="https://render.githubusercontent.com/render/math?math=c"> is
<p align="center">
<img src="https://render.githubusercontent.com/render/math?math=p_I(c) \cdot q(H \setminus c, w-1) %2B (1-p_I(c)) \cdot q(H \setminus c, w)">
</p>
by the law of total probability.

### Neural networks

The OI module uses two neural networks that estimate overall value and immediate value. They are called _OVL_ (overall value learner) and _IVL_ (immediate value learner) respectively. An OVL-IVL pair is trained for a specific number of players and decks. For the remainder of this section, we will consider the number of players <img src="https://render.githubusercontent.com/render/math?math=N"> and the number of decks <img src="https://render.githubusercontent.com/render/math?math=D"> (either 1 or 2) fixed. We also define the quantities <img src="https://render.githubusercontent.com/render/math?math=H=min(10, (52D-1)/N)">, which is the maximum hand size, and <img src="https://render.githubusercontent.com/render/math?math=C=\lfloor(N-1)/2\rfloor">. Lastly, Let <img src="https://render.githubusercontent.com/render/math?math=c"> will always denote a card in hand.

#### OVL
The features and dimensions for the input layer of the OVL are listed below. They are all discrete and encoded as one-hots.

**Feature** | **Dimension**
--- | ---
Cards left in hand | <img src="https://render.githubusercontent.com/render/math?math=H">
Tricks still wanted (one vector for each player) | <img src="https://render.githubusercontent.com/render/math?math=(H %2B 1) \cdot N">
Number of voids in hand | <img src="https://render.githubusercontent.com/render/math?math=4">
Trump not seen | <img src="https://render.githubusercontent.com/render/math?math=13D">
<img src="https://render.githubusercontent.com/render/math?math=c"> is or is not trump | <img src="https://render.githubusercontent.com/render/math?math=2">
Cards not seen in <img src="https://render.githubusercontent.com/render/math?math=c">'s suit | <img src="https://render.githubusercontent.com/render/math?math=13D">
<img src="https://render.githubusercontent.com/render/math?math=c">'s adjusted number (explained below) | <img src="https://render.githubusercontent.com/render/math?math=13D">
<img src="https://render.githubusercontent.com/render/math?math=c">'s matching copies not seen | <img src="https://render.githubusercontent.com/render/math?math=D-1">

<img src="https://render.githubusercontent.com/render/math?math=c">'s adjusted number is a modified version of <img src="https://render.githubusercontent.com/render/math?math=c">'s number that is meant to account for cards already seen (i.e., already played, in hand, or as the flipped up trump card). It can be defined as the number of cards in <img src="https://render.githubusercontent.com/render/math?math=c">'s suit that <img src="https://render.githubusercontent.com/render/math?math=c"> will beat plus the number of seen cards that would beat <img src="https://render.githubusercontent.com/render/math?math=c">. For this reason, the OVL (and IVL) will treat consecutive cards in hand as equivalent in a single-deck game.

The output of the OVL is a single value between 0 and 1 estimating <img src="https://render.githubusercontent.com/render/math?math=p_O(c)">. The final activation function is sigmoid, and all others are ReLU.

#### IVL
To estimate <img src="https://render.githubusercontent.com/render/math?math=p_I(c)">, the OI module first checks if it can definitively say <img src="https://render.githubusercontent.com/render/math?math=p_I(c)=0">. For instance, this is the case when <img src="https://render.githubusercontent.com/render/math?math=c"> is not trump and its suit is not the led suit. In single-deck, this is also the case when <img src="https://render.githubusercontent.com/render/math?math=c"> is beaten by a card already in the trick. In double-deck, it's more complicated. If <img src="https://render.githubusercontent.com/render/math?math=c"> is trump or its suit is the led suit, then the OI module first determines the number of cancels that need to occur among cards already in the trick for <img src="https://render.githubusercontent.com/render/math?math=c"> to have a chance of winning. If this number is greater than the number of players who have yet to play, then again we can say <img src="https://render.githubusercontent.com/render/math?math=p_I(c)=0">. If none of these checks pass, then the OI module resorts to the IVL.

The features and dimensions for the input layer of the IVL are listed below. Again, they are all discrete and encoded as one-hots.

**Feature** | **Dimension**
--- | ---
Tricks still wanted (one vector for each player) | <img src="https://render.githubusercontent.com/render/math?math=(H %2B 1) \cdot N">
Trump not seen | <img src="https://render.githubusercontent.com/render/math?math=13D">
Trump was led | <img src="https://render.githubusercontent.com/render/math?math=2">
Cards not seen in led suit | <img src="https://render.githubusercontent.com/render/math?math=13D">
<img src="https://render.githubusercontent.com/render/math?math=c"> is or is not trump | <img src="https://render.githubusercontent.com/render/math?math=2">
Cards not seen in <img src="https://render.githubusercontent.com/render/math?math=c">'s suit | <img src="https://render.githubusercontent.com/render/math?math=13D">
<img src="https://render.githubusercontent.com/render/math?math=c">'s adjusted number (see above) | <img src="https://render.githubusercontent.com/render/math?math=13D">
<img src="https://render.githubusercontent.com/render/math?math=c">'s matching copies not seen | <img src="https://render.githubusercontent.com/render/math?math=D-1">
Cancels required (see above) | 0 if <img src="https://render.githubusercontent.com/render/math?math=D=1">, <img src="https://render.githubusercontent.com/render/math?math=C"> if <img src="https://render.githubusercontent.com/render/math?math=D=2">

The output of the IVL is a single value between 0 and 1 estimating <img src="https://render.githubusercontent.com/render/math?math=p_I(c)">. Again, the final activation function is sigmoid, and all others are ReLU.

#### Metaparameters and training

The OVL and IVL are put into an OI module and are trained together on many games. <img src="https://render.githubusercontent.com/render/math?math=N"> AI players are put in a game, all hooked up to this same OI module and feeding data into its OVL and IVL. Since the OVL and IVL are estimating conditional probabilities of a card winning tricks, the "truth" values of these probabilities are set to 1 or 0 depending on whether that card did or did not win the trick respectively. The data used per epoch is always the data coming from some number of full games.

I have trained OVLs and IVLs typically with only one hidden layer. The number of dimensions of the hidden layer is usually set to 40 for OVL and 30 for IVL, though they seem to reach similar accuracy with hidden layer dimensions as low as 10 or even 5.

As the OVL and IVL train, I monitor the performance of the OI module in terms of its average score and the mean squared error of the OVL and IVL. I manually adjust the learning rate and amount of data per epoch accordingly, in between epochs. As learning stagnates, I decrease the learning rate and increases the amount of data per epoch to decreases variance. For <img src="https://render.githubusercontent.com/render/math?math=N=5"> and <img src="https://render.githubusercontent.com/render/math?math=D=2">, the OI module usually reaches a competent level of play after around 1000 games.