"""Stopword lists for 30+ languages, built in and configurable.

The lists are deliberately compact (the most frequent function words of each language) so they
are safe for keyword extraction, topic models and TF-IDF. Larger lists are used automatically
when NLTK's stopword corpus or the ``stopwordsiso`` package is installed (``source="auto"``).
"""

from __future__ import annotations

_RAW = {
    "en": """a about above after again against all am an and any are as at be because been before being below
        between both but by can could did do does doing down during each few for from further had has have having he
        her here hers herself him himself his how i if in into is it its itself just me more most my myself no nor not
        of off on once only or other our ours ourselves out over own same she should so some such than that the their
        theirs them themselves then there these they this those through to too under until up very was we were what
        when where which while who whom why will with would you your yours yourself yourselves""",
    "es": """a al algo algunas algunos ante antes como con contra cual cuando de del desde donde durante e el ella
        ellas ellos en entre era eran es esa esas ese eso esos esta estaba estas este esto estos fue fueron ha hay la
        las le les lo los mas me mi mis mucho muy más mí nada ni no nos nosotros o os otra otro para pero poco por
        porque que quien se sea ser si sin sobre son su sus también te tiene tu tus un una uno unos y ya yo él""",
    "fr": """a ai au aux avec ce ces cette dans de des du elle en est et eux il ils je la le les leur lui ma mais
        me mes moi mon ne nos notre nous on ou où par pas pour qu que qui sa se ses son sont sur ta te tes toi ton tu
        un une vos votre vous y à été être était ont avait c d j l m n s t""",
    "de": """aber alle als also am an auch auf aus bei bin bis bist da damit dann das dass dem den der des dich die
        dir doch du durch ein eine einem einen einer es für hab habe haben hat hatte ich ihr ihre im in ist ja jetzt
        kann kein keine mich mit nach nicht noch nur ob oder sein sich sie sind so über um und uns unter von vor war
        was wenn wer wie wir wird wo zu zum zur""",
    "it": """a ad al alla alle anche che chi ci come con da dal dalla de del della delle di e è ed era gli ha hanno
        ho i il in io la le lei li lo loro lui ma mi mio ne nei nel nella no noi non o per perché più quale quando
        quello questo se si sono su sua sue suo tra tu tutto un una uno voi""",
    "pt": """a ao aos as até com como da das de dela dele do dos e é ela ele eles em entre era essa esse esta este
        eu foi for há isso isto já lhe mais mas me meu minha muito na nas não nem no nos nós o os ou para pela pelo
        por quando que se sem ser seu sua são também te tem um uma você""",
    "nl": """aan al als bij dan dat de der deze die dit door een en er ge geen had heb hebben heeft het hier hij
        hoe hun ik in is ja je kan maar me met mij mijn na naar niet nog nu of om ons ook op over te tot u uit van
        veel voor want was wat we wel werd wie wij wordt zal ze zich zij zijn zo""",
    "sv": """att av de del den denna det detta dig din du där efter eller en ett för från går han har hon hur i
        inte jag kan man med men mig min mot nu när och om på sig sin ska som så till under upp ut var vi vid är""",
    "da": """af alle at blev da de dem den denne der det dig din du efter eller en er et for fra ham han har hun
        hvad hvis i ikke jeg kan med men mig min når og om op på sig som til ud var vi være""",
    "no": """at av da de dem den der det deg din du eller en er et etter for fra han har hun hva hvis i ikke jeg
        kan med men meg min når og om opp på seg som til ut var vi være""",
    "fi": """ei ja jo joka jos kanssa kun kuin me mutta niin nyt ole olen oli on ovat se sen siellä sinä tai tämä
        että he hän minä mitä myös ne nämä vain""",
    "pl": """a aby ale bo być by był była było były dla do gdy go i ich ja jak jako je jego jej jest jestem już
        lub ma mi mnie na nas nie nim o od po pod przez przy się są ta tak także te tego tej to tu ty w we z za że""",
    "cs": """a aby ale ani by byl byla bylo být co do i jak je jeho jejich jen jsem jsou k kde když na ne nebo o
        od po pro s se si tak také to ve v z za že""",
    "ro": """a acest această aceasta acel al ale au cu care ce cum de din este eu fi în la le lor mai mult nu o pe
        pentru sa să se si și sunt un una""",
    "hu": """a az azt be de egy el én és ez hogy is ki meg mi mint nem ő sem van volt""",
    "tr": """acaba ama ancak bazı belki ben beni benim bir biri birkaç biz bu buna bunu şu da daha de değil diye
        en gibi hem hep her için ile ise kadar ki kim mi mu mü ne neden nasıl o olan olarak ona onu onun sen siz ve
        veya ya çok çünkü""",
    "id": """ada adalah agar akan aku anda atau bagi bahwa banyak belum bisa dalam dan dari dengan di dia ia ini
        itu jadi juga kami kamu karena ke kita lagi lebih mereka namun oleh pada saja sangat saya sebagai sudah
        tetapi tidak untuk yang""",
    "ms": """ada adalah akan aku anda atau bagi bahawa banyak belum boleh dalam dan dari dengan di dia ia ini itu
        juga kami kamu kerana ke kita lagi lebih mereka oleh pada saja sangat saya sebagai sudah tetapi tidak untuk
        yang""",
    "vi": """anh bị bởi các cái của cũng cho chưa có đã đang để đến được em gì hơn khi không là lại lên mà mình
        một nào này nên những nhưng nó ra rằng rất sẽ tôi trên trong từ và vào vì với""",
    "tl": """ako ang at ay din hindi ito ka kami kayo ko lang mga na nang ng niya pa para po sa siya tayo""",
    "ru": """а без бы был была были было быть в вам вас весь во вот все всё вы где да для до его ее её если есть
        еще ещё же за и из или им их к как ко когда кто ли либо мне может мы на над нам нас не него нее неё нет ни
        них но ну о об однако он она они оно от очень по под при с со так также такой там те тем то того тоже той
        только том ты у уже хотя чего чей чем что чтобы чье эта эти это я""",
    "uk": """а але б би був була були було бути в вам вас ви від вона вони воно все де для до є же з за і й із
        їх й к коли ли мене ми на над не ні но о от по під при та так також там то тобі ти у це цей ці що щоб як я""",
    "bg": """а в во да за и или как като на не но от по с са се си след със те то това той тя че""",
    "sr": """а али да за и из или је кад као на не но од по са се су то у""",
    "el": """αλλά από για δεν είναι εγώ εδώ εκεί η θα και κι μα με μη μην να ο οι όπως ότι πολύ που πως σε στα
        στη στην στο στον τα την της τι το του τους των ένα μια""",
    "ar": """أن إن إلى أو أي ان او اي الى التي الذي الذين اللتي اللذان بعض بين ثم حتى حيث ذلك على عليه عن عند
        غير فى في قد كان كانت كل لا لم لن له لها ما مع من منذ منه هذا هذه هل هو هي و وأن ولا وقد يا يكون""",
    "fa": """از اگر اما با بر برای به تا چه چون در را که کرد کند گفت می نه هم همه و یا یک این آن است بود شد
        هست ها های خود""",
    "ur": """اس اور ایک بھی تھا تھی تھے تو جو سے سکتا کا کر کہ کو کی کے گا گی گئے لیے میں نہ نہیں وہ ہم ہو ہوں ہی
        ہیں ہے یہ""",
    "he": """אבל או אני אם אנחנו אז אחר אל אין את אתה גם הוא היא הם הן היה זה זאת יש כי כל לא לו לי מה מי מן
        על עם של""",
    "hi": """अपना अपनी अपने आप इस इसके इसी उस उसके उन उनके एक और कर करता करते करना कहा का की किया किसी कुछ के
        को कोई गया जब जा जाता जो तक तथा तो था थी थे दिया द्वारा न नहीं ने पर फिर बहुत भी मैं यह यहाँ या रहा रहे लिए
        वह वे सकता से हम हुआ हुई हुए है हैं हो होता होने""",
    "mr": """आणि आहे आहेत एक काही की केला केली केले त्या त्याचा त्यांच्या ते तो ना नाही मध्ये या व हा ही होता
        होती होते""",
    "ne": """अनि एक कि को छ छन त तर थियो पनि भएको भने मा र लाई ले हो""",
    "bn": """অনেক আমার আমি আর এই এক এটা এবং ও কথা কি কিন্তু কে কোন করা করে করেন জন্য তার তারা তিনি থেকে
        না নিয়ে বা যে সব সে হয় হয়ে হবে""",
    "pa": """ਅਤੇ ਇਸ ਇਹ ਉਸ ਇੱਕ ਕਿ ਕੀ ਕੇ ਕੋ ਜੋ ਤੇ ਦਾ ਦੀ ਦੇ ਨਾਲ ਨੂੰ ਨੇ ਵਿੱਚ ਸੀ ਹੈ ਹਨ""",
    "gu": """અને આ એ એક કે છે છો તે થી નથી ને નો પણ માં માટે હતું""",
    "ta": """அது அந்த அவர் அவன் அவள் இது இந்த ஒரு என்று மற்றும் உள்ள இருந்து என அல்லது போன்ற""",
    "te": """అది అని ఈ ఆ ఒక కూడా మరియు లో నుండి కాని చేసిన ఉంది""",
    "kn": """ಅದು ಈ ಆ ಒಂದು ಮತ್ತು ಎಂದು ಇದೆ ಅವರು ಇದು""",
    "ml": """അത് ഈ ആ ഒരു എന്ന ഉം ആണ് ഇത് അവർ""",
    # romanised Hindi / Hinglish, as typed on phones and social media
    "hi-latn": """aap aur bahut bhi ho hai hain hota hum hun jo ka kar kaise ke ki kitna ko koi kuch kya kyun
        mai main mein mera meri mujhe na nahi nahin par pe se tha the thi to tum tu woh wo ye yeh yaar""",
    "zh": """的 了 和 是 在 我 有 他 这 你 也 就 都 一个 们 着 没有 自己 那 她 它 吧 吗 呢 啊 与 及 或 而 被 把
        让 对 从 但 很 地 得 之 其 此 该 等 么 什么 这个 那个 我们 你们 他们 因为 所以 如果 虽然 可以 已经 还 又 再""",
    "ja": """の に は を た が で て と し れ さ ある いる も する から な こと として い や れる など なっ ない この
        ため その あっ よう また もの という あり まで られ なる へ か だ これ によって により おり より による ず なり
        られる において ば なかっ なく しかし について せ だっ その後 できる それ う ので なお のみ でき き つ における
        および いう さらに でも ら たり その他 に関する たち ます ん なら""",
    "ko": """이 그 저 것 수 등 들 및 에 의 가 을 를 은 는 로 으로 와 과 도 에서 하다 있다 되다 않다 없다 나 우리
        그리고 하지만 또는""",
    "th": """และ ที่ ของ ใน เป็น มี ได้ ไม่ จะ ให้ ว่า กับ แล้ว การ ก็ นี้ อยู่ คือ ไป มา""",
}

STOPWORDS: dict = {lang: frozenset(words.split()) for lang, words in _RAW.items()}
LANGUAGES_WITH_STOPWORDS = tuple(sorted(STOPWORDS))

_NLTK_NAMES = {"en": "english", "es": "spanish", "fr": "french", "de": "german", "it": "italian",
               "pt": "portuguese", "nl": "dutch", "sv": "swedish", "da": "danish", "no": "norwegian",
               "fi": "finnish", "ru": "russian", "tr": "turkish", "ar": "arabic", "el": "greek", "hu": "hungarian",
               "ro": "romanian", "id": "indonesian", "ne": "nepali", "zh": "chinese", "he": "hebrew",
               "bn": "bengali", "ta": "tamil", "sl": "slovene", "kk": "kazakh", "az": "azerbaijani", "tg": "tajik"}


def _external(lang: str, source: str) -> frozenset:
    if source in ("auto", "stopwordsiso"):
        try:
            import stopwordsiso   # type: ignore[import-not-found]
            if stopwordsiso.has_lang(lang):
                return frozenset(stopwordsiso.stopwords(lang))
        except Exception:      # noqa: BLE001 - optional
            if source == "stopwordsiso":
                raise
    if source in ("auto", "nltk") and lang in _NLTK_NAMES:
        try:
            from nltk.corpus import stopwords as nltk_stop
            return frozenset(nltk_stop.words(_NLTK_NAMES[lang]))
        except Exception:      # noqa: BLE001 - optional; corpus may not be downloaded
            if source == "nltk":
                raise
    return frozenset()


def get_stopwords(language: str | list = "en", *, extra=(), remove=(), source: str = "builtin") -> frozenset:
    """Stopwords for one language code (``"hi"``, ``"ar"``, ``"zh"`` ...) or several (a list).

    ``source="builtin"`` (default, deterministic), ``"auto"`` (adds NLTK / stopwordsiso when
    installed), ``"nltk"`` or ``"stopwordsiso"``. ``extra`` adds words; ``remove`` keeps words
    that matter for your task (e.g. ``"not"`` for sentiment).
    """
    langs = [language] if isinstance(language, str) else list(language or [])
    words: set = set()
    for lang in langs:
        lang = (lang or "").lower().replace("_", "-")
        if lang not in STOPWORDS:
            lang = lang.split("-")[0]
        words |= STOPWORDS.get(lang, frozenset())
        if source != "builtin":
            words |= _external(lang, source)
    words |= {w.lower() for w in extra}
    words -= {w.lower() for w in remove}
    return frozenset(words)
