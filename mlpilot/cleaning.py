# === Core Python ===
import os
import re
import math
import json
import shutil
import base64
import warnings
import logging
from typing import Dict, List

# === Data Handling ===
import pandas as pd
import polars as pl

# === Optional, heavier dependencies: imported on first use (see the extras in pyproject) ===
import difflib
import functools
import getpass
import importlib

# === Sklearn ===
from sklearn.impute import KNNImputer

# === Rust compute backend ===
# CPU-bound work (text cleaning, symbol stripping, IQR outliers, skewness,
# correlation/multicollinearity, JSON detection) is delegated to this compiled
# Rust extension for speed and real (GIL-free) parallelism.
from . import _rustcore
from .core import MLPilotWarning as _ACWarning

_EXTRA_FOR = {"nltk": "nlp", "matplotlib": "dashboard", "missingno": "dashboard", "plotly": "dashboard",
              "pyfiglet": "dashboard", "presidio_analyzer": "pii", "presidio_anonymizer": "pii",
              "langchain_anthropic": "llm"}


def _require(module: str):
    """Import an optional dependency, or explain which extra installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        extra = _EXTRA_FOR.get(module.split(".")[0], "all")
        raise ImportError(f"This feature needs '{module.split('.')[0]}': "
                          f'pip install "dataspoof-mlpilot[{extra}]"  (or [all])') from exc


class _Lazy:
    """A module that is imported the first time one of its attributes is used."""

    def __init__(self, module: str):
        self._module, self._mod = module, None

    def __getattr__(self, name):
        if self._mod is None:
            self._mod = _require(self._module)
        return getattr(self._mod, name)


plt = _Lazy("matplotlib.pyplot")
msno = _Lazy("missingno")
px = _Lazy("plotly.express")
go = _Lazy("plotly.graph_objects")


def _quiet(fn):
    """Silence noisy third-party warnings while the interactive helpers run (only then:
    importing the library never changes the application's warning filters)."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            warnings.simplefilter("default", _ACWarning)
            for noisy in ("presidio-analyzer", "presidio_analyzer", "presidio-anonymizer", "presidio_anonymizer"):
                logging.getLogger(noisy).setLevel(logging.ERROR)
            return fn(*args, **kwargs)
    return wrapper


# A standard English stopword list, used when NLTK's corpus isn't available (offline installs).
_FALLBACK_STOPWORDS = """i me my myself we our ours ourselves you you're you've you'll you'd your yours yourself
yourselves he him his himself she she's her hers herself it it's its itself they them their theirs themselves what
which who whom this that that'll these those am is are was were be been being have has had having do does did doing a
an the and but if or because as until while of at by for with about against between into through during before after
above below to from up down in out on off over under again further then once here there when where why how all any both
each few more most other some such no nor not only own same so than too very s t can will just don don't should
should've now d ll m o re ve y ain aren aren't couldn couldn't didn didn't doesn doesn't hadn hadn't hasn hasn't haven
haven't isn isn't ma mightn mightn't mustn mustn't needn needn't shan shan't shouldn shouldn't wasn wasn't weren weren't
won won't wouldn wouldn't""".split()


@functools.lru_cache(maxsize=1)
def _stopwords() -> tuple:
    """NLTK's English stopwords if installed (downloaded once, on first use; never when the
    AC_OFFLINE environment variable is set), else the built-in list."""
    try:
        nltk = importlib.import_module("nltk")
        logging.getLogger("nltk").setLevel(logging.ERROR)
        try:
            from nltk.corpus import stopwords
            return tuple(stopwords.words("english"))
        except LookupError:
            if os.environ.get("AC_OFFLINE"):
                raise
            nltk.download("stopwords", quiet=True)
            from nltk.corpus import stopwords
            return tuple(stopwords.words("english"))
    except Exception:
        return tuple(_FALLBACK_STOPWORDS)


@functools.lru_cache(maxsize=1)
def _lemmatizer():
    """WordNet lemmatizer if NLTK + WordNet are available; otherwise words are left as they are."""
    try:
        nltk = importlib.import_module("nltk")
        from nltk.stem import WordNetLemmatizer
        lem = WordNetLemmatizer()
        try:
            lem.lemmatize("tests")
        except LookupError:
            if os.environ.get("AC_OFFLINE"):
                raise
            nltk.download("wordnet", quiet=True)
            lem.lemmatize("tests")
        return lem.lemmatize
    except Exception:
        return lambda word: word


def _to_f64_list(series):
    """Convert a Polars numeric Series to a list of floats, mapping nulls to NaN
    so the Rust backend (which ignores NaN) sees the same data Polars would."""
    return [float(x) if x is not None else float("nan") for x in series.to_list()]






def print_section_header(title):
    """Prints a formatted section header with dashes."""
    print("\n" + "-" * 100)
    print(f"{title.center(100)}")
    print("-" * 100 + "\n")




def print_header(title):
    """Prints a formatted section header with ASCII art font centered in the terminal."""
    try:
        ascii_banner = importlib.import_module("pyfiglet").figlet_format(title, font="slant")
    except ImportError:                                    # plain banner without the [dashboard] extra
        ascii_banner = f"== {title} =="
    terminal_width = shutil.get_terminal_size().columns  # Get terminal width

    # Split the banner into lines and center each line
    for line in ascii_banner.split("\n"):
        print(line.center(terminal_width))  



def load_data(file_path):
    """Load data from different formats using polars."""

    print_header("Automated Cleaning")
    print_header("by DataSpoof")
    print_section_header("Loading Data")
    file_path = str(file_path)
    lower = file_path.lower()
    if lower.endswith('.csv'):
        return pl.read_csv(file_path,infer_schema_length=10000,try_parse_dates=True,ignore_errors=False)
    elif lower.endswith('.tsv'):
        return pl.read_csv(file_path, separator='\t')
    elif lower.endswith(('.json', '.ndjson', '.jsonl')):
        try:
            return pl.read_json(file_path)
        except Exception:                     # one JSON object per line (NDJSON / JSON Lines)
            return pl.read_ndjson(file_path)
    elif lower.endswith('.parquet'):
        return pl.read_parquet(file_path)
    # Excel and everything else mlpilot.read understands (globs, URLs, cloud paths, Arrow, Avro ...)
    from .ingestion import read
    df = read(file_path)
    return df.collect() if isinstance(df, pl.LazyFrame) else df




contractions = {"ain't": "am not", "aren't": "are not", "can't": "cannot", 
"can't've": "cannot have", "'cause": "because", "could've": "could have", 
"couldn't": "could not", "couldn't've": "could not have", "didn't": "did not", 
"doesn't": "does not", "don't": "do not", "hadn't": "had not", "hadn't've": "had not have",
"hasn't": "has not", "haven't": "have not", "he'd": "he would", "he'd've": "he would have",
"he'll": "he will", "he's": "he is", "how'd": "how did", "how'll": "how will",
"how's": "how is", "i'd": "i would", "i'll": "i will", "i'm": "i am", "i've": "i have",
"isn't": "is not", "it'd": "it would", "it'll": "it will", "it's": "it is",
"let's": "let us", "ma'am": "madam", "mayn't": "may not", "might've": "might have",
"mightn't": "might not", "must've": "must have", "mustn't": "must not",
"needn't": "need not", "oughtn't": "ought not", "shan't": "shall not",
"sha'n't": "shall not", "she'd": "she would", "she'll": "she will", "she's": "she is",
"should've": "should have", "shouldn't": "should not", "that'd": "that would",
"that's": "that is", "there'd": "there had", "there's": "there is", "they'd": "they would",
"they'll": "they will", "they're": "they are", "they've": "they have", "wasn't": "was not",
"we'd": "we would", "we'll": "we will", "we're": "we are", "we've": "we have",
"weren't": "were not", "what'll": "what will", "what're": "what are", "what's": "what is",
"what've": "what have", "where'd": "where did", "where's": "where is", "who'll": "who will",
"who's": "who is", "won't": "will not", "wouldn't": "would not", "you'd": "you would",
"you'll": "you will", "you're": "you are", "wfh": "work from home", "wfo": "work from office",
"idk": "i do not know", "brb": "be right back", "btw": "by the way", "tbh": "to be honest",
"omw": "on my way", "lmk": "let me know", "fyi": "for your information",
"imo": "in my opinion", "smh": "shaking my head", "nvm": "never mind",
"ikr": "i know right", "fr": "for real", "rn": "right now", "gg": "good game",
"dm": "direct message", "afaik": "as far as i know", "bff": "best friends forever",
"ftw": "for the win", "hmu": "hit me up", "ggwp": "good game well played"}





def preprocess_text(text, remove_stopwords=True, language="en"):
    """Clean a single text value.

    English (default): lowercasing, contraction expansion, URL/mention/special-char/emoji stripping,
    tokenization and stopword removal in the Rust backend, then WordNet lemmatization.

    Any other language (``language="hi"``, ``"ar"``, ``"zh"`` ... or ``"auto"`` to detect it): Unicode
    normalization, URL/mention/emoji removal, language-aware tokenization (Hindi vowel signs kept,
    Chinese/Japanese segmented) and that language's stopwords - see ``mlpilot.text``.
    """
    if text is None or not isinstance(text, str):
        return ""
    if language != "en":
        from .text.language import detect_language
        lang = detect_language(text) if language == "auto" else language
        if lang != "en":
            return _preprocess_multilingual(text, lang, remove_stopwords)
    stop = list(_stopwords()) if remove_stopwords else []
    cleaned = _rustcore.preprocess_texts([text], stop, remove_stopwords)[0]
    lemmatize = _lemmatizer()
    return " ".join(lemmatize(word) for word in cleaned.split())




def _preprocess_multilingual(text, language, remove_stopwords):
    from .text import get_stopwords, normalize_text, tokenize
    norm = normalize_text(text, language=language, urls="remove", emails="remove", mentions="remove",
                          emoji="remove", punctuation="remove", arabic="standard")
    words = tokenize(norm, language=language, cjk="auto",
                     stopwords=get_stopwords(language) if remove_stopwords else None)
    return " ".join(words)


def detect_column_types_and_process_text(df):
    """
    Detect whether string columns in a Polars DataFrame are likely categorical, text, or JSON.
    
    This function categorizes string columns as:
    - 'categorical': Columns with relatively few unique values compared to total rows
    - 'text': Columns with many unique values and longer string lengths
    - 'json': Columns containing valid JSON objects/arrays
    
    Parameters:
    -----------
    df : pl.DataFrame
        The input Polars DataFrame to analyze
        
    Returns:
    --------
    tuple:
        (DataFrame with analysis results, set of categorical columns, set of text columns, set of json columns)
    """
    print_section_header("Checking whether column is string or text or json and peprocess text column")


    # Get only string columns
    string_cols = [col for col in df.columns if df[col].dtype == pl.Utf8]
    
    if not string_cols:
        return (pl.DataFrame({"column": [], "type": [], "unique_ratio": [], "avg_length": []}), 
                set(), set(), set())
    
    results = []
    categorical_cols = set()
    text_cols = set()
    json_cols = set()
    
    # Number of rows in the dataframe
    row_count = df.height
    
    for col in string_cols:
        # Calculate metrics
        unique_count = df[col].n_unique()
        unique_ratio = unique_count / row_count if row_count > 0 else 0
        
        # Calculate average string length using a more reliable approach
        try:
            # Try different string length methods depending on Polars version
            avg_length = df.select(
                pl.mean(pl.col(col).cast(pl.Utf8).str.length()).alias("avg_length")
            ).item()
        except AttributeError:
            try:
                # Alternative approach using string_length expression
                avg_length = df.select(
                    pl.mean(pl.string_length(pl.col(col))).alias("avg_length")
                ).item()
            except:
                # Fallback to a manual calculation if needed
                non_null = df.filter(pl.col(col).is_not_null())
                if non_null.height > 0:
                    avg_length = sum(len(str(x)) for x in non_null[col].to_list()) / non_null.height
                else:
                    avg_length = 0
        
        # Check if column contains JSON
        is_json = False
        json_sample_count = min(30, df.height)  # Check up to 30 rows for efficiency
        
        if json_sample_count > 0:
            # Take a sample of non-null values
            sample_values = df.filter(pl.col(col).is_not_null()).head(json_sample_count)[col].to_list()
            
            # JSON detection heuristic (Rust backend): >=50% of sampled non-null
            # values both look like a JSON object/array and parse successfully.
            is_json = _rustcore.detect_json_sample([str(v).strip() for v in sample_values])
        
        # Determine column type
        if is_json:
            col_type = "json"
            json_cols.add(col)
        elif unique_ratio < 0.2 or (unique_count < 50 and avg_length < 20):
            col_type = "categorical"
            categorical_cols.add(col)
        else:
            col_type = "text"
            text_cols.add(col)
            # Batch the whole column through the Rust backend in one call
            # (parallel, GIL released), then lemmatize in Python for parity.
            cleaned = _rustcore.preprocess_texts(df[col].to_list(), list(_stopwords()), True)
            lemmatize = _lemmatizer()
            processed = [" ".join(lemmatize(w) for w in c.split()) for c in cleaned]
            df = df.with_columns(pl.Series(col, processed))
 
            
        results.append({
            "column": col,
            "type": col_type,
            "unique_ratio": round(unique_ratio, 3),
            "avg_length": round(avg_length, 1) if avg_length is not None else None,
            "unique_count": unique_count,
            "is_json": is_json
        })
    
    result_df = pl.DataFrame(results)
    
    # Print the sets in the desired format
    print(f"Categorical columns are {categorical_cols}")
    print(f"Text columns are {text_cols}") 
    print(f"Json columns are {json_cols}")
    
    return df













def check_data_types(df):
    """Check the data types of columns."""
    print_section_header("Checking Data Types")
    print(df.dtypes)
    return df.dtypes

_SYMBOLS = r"[\$₹€£,\s]"            # currency signs, thousands separators, spaces (never '-': that is a sign)


def _currency_columns(df, min_share: float = 0.9) -> dict:
    """Text columns that are numbers once currency symbols and separators are removed:
    ``{column: cleaned Float64 series}``. Dates, phone numbers and words with hyphens don't qualify."""
    out = {}
    for col, dtype in df.schema.items():
        if dtype != pl.Utf8:
            continue
        s = df[col]
        if not s.str.contains(r"[\$₹€£,]").any():
            continue
        cleaned = s.str.replace_all(_SYMBOLS, "").cast(pl.Float64, strict=False)
        non_null = s.drop_nulls().len()
        if non_null and cleaned.drop_nulls().len() / non_null >= min_share:
            out[col] = cleaned.alias(col)
    return out


def replace_symbols_and_convert_to_float(df):
    """Convert currency / formatted-number text columns ("$1,250", "₹ 3,400.50") to Float64.

    Only text columns where almost every value becomes a number are converted; negative signs
    are kept, and dates, codes and hyphenated text are left unchanged."""
    print_section_header("Handling Symbols & Conversion")
    converted = _currency_columns(df)
    if converted:
        print("Converted formatted-number columns to numbers:", list(converted))
        df = df.with_columns(list(converted.values()))
    return df



def replace_symbols(df):
    """Strip currency symbols and thousands separators from formatted-number text columns.

    Same column rule as :func:`replace_symbols_and_convert_to_float` (text that is a number once
    the symbols are gone); other text, including dates and hyphenated values, is untouched."""
    converted = _currency_columns(df)
    for col in converted:
        values = df[col].cast(pl.Utf8, strict=False).to_list()
        df = df.with_columns(pl.Series(col, [None if v is None else re.sub(_SYMBOLS, "", v) for v in values]))
    return df



def fix_incorrect_data_types(df, min_share: float = 0.9):
    """Convert text columns that hold numbers ("12", " 3.5 ", "1e3") to numeric dtypes.

    A column is converted only when at least ``min_share`` of its non-missing values parse as
    numbers, so genuine text columns are never wiped to nulls. Works on Polars and pandas frames."""
    if isinstance(df, pd.DataFrame):
        df = df.copy()
        for col in df.columns:
            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
                parsed = pd.to_numeric(df[col].astype("string").str.strip(), errors="coerce")
                non_null = df[col].notna().sum()
                if non_null and parsed.notna().sum() / non_null >= min_share:
                    df[col] = parsed
        return df
    for col, dtype in df.schema.items():
        if dtype != pl.Utf8:
            continue
        stripped = df[col].str.strip_chars()
        parsed = stripped.cast(pl.Int64, strict=False)
        if parsed.drop_nulls().len() < stripped.drop_nulls().len():
            parsed = stripped.cast(pl.Float64, strict=False)
        non_null = df[col].drop_nulls().len()
        if non_null and parsed.drop_nulls().len() / non_null >= min_share:
            df = df.with_columns(parsed.alias(col))
    return df


def fix_spelling_errors_in_columns(df):
    """Fix spelling errors in column names by interacting with the user."""
    
    print("Checking for spelling errors in column names:")
    for idx, col in enumerate(df.columns, start=1):
        print(f"{idx}. {col}")

    print("\n" + "-" * 40)
    
    incorrect_columns = input("Enter the index of the columns with incorrect spelling (comma-separated), or press Enter to skip: ").strip()

    if not incorrect_columns:
        print("No changes made.")
        return df

    incorrect_columns = incorrect_columns.split(',')
    incorrect_columns = [df.columns[int(i.strip()) - 1] for i in incorrect_columns if i.strip().isdigit()]

    corrected_columns = {}
    
    for col in incorrect_columns:
        suggestion = difflib.get_close_matches(col, df.columns, n=1, cutoff=0.8)
        if suggestion and suggestion[0] != col:
            print(f"Suggested correction for '{col}': {suggestion[0]}")

        correct_spelling = input(f"Enter the correct spelling for '{col}' (or press Enter to keep it unchanged): ").strip()
        
        if correct_spelling:
            corrected_columns[col] = correct_spelling

    # Rename columns
    df = df.rename(corrected_columns)
    
    print("Updated Column Names:")
    print("-" * 40)
    print(df.columns)
    
    return df

# Corrections log: opened lazily on the first correction (importing the library must not
# create files or reconfigure the application's logging), and skipped if not writable.
_corrections_log = logging.getLogger("mlpilot.corrections")


def _log_correction(message, level=logging.INFO):
    if not _corrections_log.handlers:
        _corrections_log.propagate = False
        _corrections_log.setLevel(logging.INFO)
        try:
            handler = logging.FileHandler("corrections.log", delay=True)
            handler.setFormatter(logging.Formatter("%(asctime)s - %(message)s"))
        except OSError:
            handler = logging.NullHandler()
        _corrections_log.addHandler(handler)
    try:
        _corrections_log.log(level, message)
    except OSError:
        pass

# System prompt for categorical value correction
CATEGORICAL_CORRECTION_PROMPT = """
You are a data validation expert. Your task is to correct spelling errors and inconsistencies in categorical values.
- Ensure all values are standardized and correctly spelled.
- Return the corrected values **in the same order** as provided.
- Use a bullet-point format (one value per line).

Example input:
Column: ProductCategory
Values: ['elecronics', 'fashon', 'Electronics', 'fasihon', 'home_appl']

Expected output:
- Electronics
- Fashion
- Electronics
- Fashion
- Home Appliances

Example input:
Column: ProductCategory
Values: ['good', 'bad', 'goo', 'ba']

Expected output:
- good
- bad
- good
- bad

"""



def fix_spelling_errors_in_categorical(df):
    """Fix spelling errors in categorical columns using Claude AI or manual input."""
    print_section_header("Fix spelling errors in categorical columns")
    
    user_choice = input("Do you want to correct spelling errors in categorical columns? (yes/no): ").strip().lower()
    if user_choice not in ["yes", "y"]:
        print("Skipping spell-checking.")
        return df

    method_choice = input("Choose correction method: (1) Automatic (Claude AI) (2) Manual: ").strip()
    
    if method_choice == "1":
        ChatAnthropic = _require("langchain_anthropic").ChatAnthropic
        api_key = os.environ.get("ANTHROPIC_API_KEY") or getpass.getpass("Enter your Claude API key: ")
        model = ChatAnthropic(model="claude-opus-5-5", api_key=api_key)
    else:
        model = None  # No AI model needed for manual correction

    categorical_columns = [col for col in df.columns if df[col].dtype == pl.Utf8]

    for col in categorical_columns:
        unique_values = df[col].drop_nulls().unique().to_list()
        
        if method_choice == "1":
            corrected_values = correct_categorical_values(model, col, unique_values)
        else:
            corrected_values = manual_correction(col, unique_values)
        
        correction_map = dict(zip(unique_values, corrected_values))
        
        print(f"\nColumn: {col}\nOriginal Values: {unique_values}\nCorrected Values: {corrected_values}")

        # Log corrections
        for old_value, new_value in correction_map.items():
            if old_value != new_value:
                _log_correction(f"Column: {col} | '{old_value}' -> '{new_value}'")

        df = df.with_columns(pl.col(col).replace(correction_map).alias(col))
    
    return df


def correct_categorical_values(model, column_name: str, values: list) -> list:
    """Corrects categorical column values using Claude AI."""
    text = f"Column: {column_name}\nValues: {', '.join(values)}"
    model_input = [
        {"role": "system", "content": CATEGORICAL_CORRECTION_PROMPT},
        {"role": "user", "content": text},
    ]
    response = model.invoke(model_input)

    # Ensure response is properly formatted and split into a clean list
    corrected_values = response.content.strip().split("\n")

    # If response length is incorrect, return original values
    if len(corrected_values) != len(values):
        _log_correction(f"Unexpected response format for column '{column_name}'. Received: {response.content}", logging.WARNING)
        return values  # Return original values if there's an issue

    return corrected_values


def manual_correction(column_name: str, values: list) -> list:
    """Allows user to manually correct categorical values."""
    corrected_values = []
    print(f"\nManual correction for column: {column_name}")
    
    for val in values:
        new_val = input(f"Correct '{val}' (press enter to keep it unchanged): ").strip()
        corrected_values.append(new_val if new_val else val)
    
    return corrected_values



def handle_negative_values(df):
    """Handle negative values by printing column names with negatives and replacing them with absolute values."""
    print_section_header("Checking for Negative Values")

    # Identify numerical columns in Polars
    numeric_cols = [col for col, dtype in df.schema.items() if dtype in [pl.Float64, pl.Int64, pl.Int32, pl.Float32]]

    # Iterate over numerical columns and check for negatives (Rust backend)
    for col in numeric_cols:
        if _rustcore.has_negative(_to_f64_list(df[col])):
            print(f"Column '{col}' contains negative values.")

            # Replace negative values with their absolute counterparts
            df = df.with_columns(pl.col(col).abs().alias(col))

    return df



def handle_missing_values(df):
    """Handle missing values with visualization."""
    print_section_header("Checking for missing values and fixing it")
    missing_columns = [col for col in df.columns if df[col].null_count() > 0]
    
    if missing_columns:
        print("Columns containing missing values:", missing_columns)
    else:
        print("No missing values found.")
    
    try:                                         # the chart is optional; imputation is not
        plt.figure(figsize=(10, 6))
        msno.bar(df.to_pandas())
    except ImportError as exc:
        print(f"(Skipping the missing-values chart: {exc})")

    # KNN imputation over the numeric columns that have at least one value (an all-empty column
    # would be dropped by the imputer and shift every later column).
    num_cols = [c for c, t in df.schema.items() if t.is_numeric() and df[c].null_count() < df.height]
    if num_cols and any(df[c].null_count() for c in num_cols):
        num_array = df.select(num_cols).cast(pl.Float64).to_numpy()
        imputed_values = KNNImputer(n_neighbors=5).fit_transform(num_array)
        filled = [c for c in num_cols if df[c].null_count()]       # complete columns keep their dtype
        print(f"Imputed {len(filled)} numeric columns with KNN: {filled}")
        df = df.with_columns([pl.Series(c, imputed_values[:, num_cols.index(c)]) for c in filled])

    categorical_cols = df.select(pl.col(pl.Utf8, pl.Categorical)).columns
    for col in categorical_cols:
        modes = df[col].drop_nulls().mode().to_list()     # a mostly-empty column's mode would be null
        if modes and df[col].null_count():
            df = df.with_columns(df[col].fill_null(modes[0]))

    return df


def handle_duplicates(df):
    """Handle duplicate records."""
    print_section_header("Checking for duplicate values and fixing it")
    duplicate_count = df.is_duplicated().sum()
    if duplicate_count > 0:
        print(f"Duplicate rows found: {duplicate_count}. Dropping duplicates...")
        df = df.unique()
    else:
        print("No duplicate rows found.")
    return df

def check_outliers(df):
    """Check for outliers using IQR method."""
    numerical_cols = df.select(pl.col(pl.Float64, pl.Int64)).columns
    outliers = {}
    for col in numerical_cols:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        if Q1 is None or Q3 is None:            # an all-empty column has no quartiles
            continue
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        outliers[col] = df.filter((df[col] < lower_bound) | (df[col] > upper_bound))
    return outliers

def remove_outliers(df):
    """Remove outliers using the IQR method for numerical columns (Rust backend)."""
    numerical_cols = df.select(pl.col(pl.Float64, pl.Int64)).columns
    for col in numerical_cols:
        keep_mask = _rustcore.iqr_keep_mask(_to_f64_list(df[col]))
        df = df.filter(pl.Series(keep_mask) | df[col].is_null())     # a missing value is not an outlier
    return df



def check_problem_type(df, target_col):
    """Determine whether the problem is classification or regression."""
    unique_values = df[target_col].n_unique()
    
    if df[target_col].dtype in [pl.Float32, pl.Float64, pl.Int32, pl.Int64] and unique_values > 10:
        print(f"Detected a regression problem (continuous target column '{target_col}'). Skipping class balancing.")
        return "regression"
    else:
        print(f"Detected a classification problem (categorical/discrete target column '{target_col}').")
        return "classification"

def check_and_handle_imbalance(df, target_col):
    """
    Check for class imbalance and handle it using user-selected undersampling or oversampling.
    
    Parameters:
    - df (pl.DataFrame): The input Polars dataframe
    - target_col (str): The name of the target column
    
    Returns:
    - pl.DataFrame: A balanced dataframe or the original if skipped
    """
    
    if check_problem_type(df, target_col) == "regression":
        return df  # Skip class balancing if it's a regression problem
    
    # Original Class Distribution
    class_counts = df[target_col].value_counts().sort("count")
    min_count, max_count = class_counts["count"].min(), class_counts["count"].max()
    imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
    
    print("Original Class Distribution:")
    print(class_counts)

    if imbalance_ratio > 1.5:
        print(f"\nThe target column '{target_col}' is **imbalanced**.")
        
        # Ask the user for input
        method = input("\nChoose a balancing method - 'oversampling', 'undersampling', or press Enter to skip: ").strip().lower()
        
        if method == "":
            print("\nSkipping class balancing.")
            return df

        balanced_df = []

        if method == "oversampling":
            max_samples = max_count
            for label in class_counts[target_col].to_list():
                subset = df.filter(df[target_col] == label)
                additional_samples = subset.sample(n=max_samples - len(subset), with_replacement=True)
                balanced_df.append(subset)
                balanced_df.append(additional_samples)

        elif method == "undersampling":
            min_samples = min_count
            for label in class_counts[target_col].to_list():
                subset = df.filter(df[target_col] == label)
                subset = subset.sample(n=min_samples)  # Undersample to match the smallest class
                balanced_df.append(subset)

        else:
            raise ValueError("\nInvalid method. Please choose 'oversampling', 'undersampling', or press Enter to skip.")

        # Combine all balanced samples and shuffle
        df = pl.concat(balanced_df).sample(fraction=1.0, shuffle=True)

        # Print New Class Distribution
        print("\nBalanced Class Distribution:")
        print(df[target_col].value_counts().sort("count"))

    return df

def check_skewness(df):
    """Skewness of every numeric column: ``{column: skewness}`` (nulls ignored)."""
    return {c: df[c].drop_nulls().skew() for c, t in df.schema.items() if t.is_numeric()}

def fix_skewness(df):
    """Fix skewness using log transformation (skewness computed in Rust)."""
    numerical_cols = df.select(pl.col(pl.Float64, pl.Int64)).columns
    for col in numerical_cols:
        # log1p is only defined for values > -1; leave columns with larger negatives alone
        if _rustcore.skewness(_to_f64_list(df[col])) > 1 and (df[col].min() or 0) >= 0:
            df = df.with_columns((df[col] + 1).log().alias(col))
    return df

def check_multicollinearity(df, threshold=0.7):
    """Check for multicollinearity and drop highly correlated features.

    The correlation matrix and drop-list are computed in the Rust backend."""
    num_df = df.select(pl.col(pl.Float64, pl.Int64))
    names = num_df.columns

    to_drop = []
    if len(names) >= 2:
        columns = [_to_f64_list(num_df[c]) for c in names]
        to_drop = _rustcore.collinear_to_drop(columns, names, threshold)

    if to_drop:
        print(f"Dropping highly correlated columns: {', '.join(to_drop)}")
        df = df.drop(to_drop)
    else:
        print("No highly correlated features found above the threshold.")

    return df



def check_cardinality(df: pl.DataFrame):
    """
    Check the cardinality (number of unique values) of categorical columns and remove columns with only one unique value.

    Parameters:
        df (pl.DataFrame): The input DataFrame.

    Returns:
        pl.DataFrame: The DataFrame after removing low-cardinality columns.
        dict: A dictionary with column names as keys and their cardinality as values.
    """
    print_section_header("Checking for Cardinality")
    
    # Select categorical columns
    categorical_cols = [col for col in df.columns if df[col].dtype in [pl.Utf8, pl.Categorical]]
    print(f"Categorical columns found: {categorical_cols}")
    
    # Calculate cardinality
    cardinality = {col: df[col].n_unique() for col in categorical_cols}
    print(f"Cardinality of categorical columns:\n{cardinality}")
    
    # Remove columns with only one unique value
    low_cardinality_cols = [col for col, count in cardinality.items() if count == 1]
    if low_cardinality_cols:
        print(f"\nRemoving columns with only one unique value: {low_cardinality_cols}")
        df = df.drop(low_cardinality_cols)
    else:
        print("\nNo columns removed because there are no low cardinality columns")
    
    return df, cardinality

def save_cleaned_data(df: pl.DataFrame, file_name="cleaned_data.csv", quantize=True):
    """
    Save cleaned DataFrame to a CSV file, optionally with compact (value-preserving) numeric types.
    
    Parameters:
    - df (pl.DataFrame): The input Polars dataframe.
    - file_name (str): The name of the CSV file.
    - quantize (bool): Whether to shrink numeric types without changing values (default: True).
    
    Returns:
    - None
    """
    
    print("\n🔹 Saving cleaned data...")

    if quantize:
        # Smaller types without changing values: integers to the smallest type that holds them
        # (a blind Int64 -> Int32 cast failed on ids above 2.1 billion), floats to Float32 only
        # when every value round-trips at its written precision (see mlpilot.compression).
        from .compression import optimize_dtypes
        df, _ = optimize_dtypes(df, categorical=None)

    # Save to CSV
    df.write_csv(file_name)
    print(f"✅ Cleaned data saved to {file_name}")
    return df


def save_dashboard(html_content, filename="dashboard.html"):
    OUTPUT_DIR = "output/eda/"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, filename), "w", encoding="utf-8") as f:
        f.write(html_content)

@_quiet
def generate_dashboard(df: pl.DataFrame, background_image_path: str = None):
    """Render an interactive, enterprise-style EDA dashboard.

    Writes ``output/eda/dashboard.html`` with a collapsible sidebar (Overview /
    Univariate / Bivariate / Multivariate), a hamburger toggle, KPI cards, an
    interactive data-quality panel, a data preview, and Plotly charts. The
    Univariate tab has a column picker; the Bivariate tab has X / Y / Color
    pickers that plot the chosen pair on demand. Charts lazy-render per section.
    """
    if df is None:
        raise ValueError(
            "generate_dashboard received None. Pass a DataFrame, e.g. the value "
            "returned by clean_data(df) or load it with load_data('cleaned_data.csv')."
        )

    df_pandas = df.to_pandas()
    num_cols = df.select(pl.col(pl.Float64, pl.Int64)).columns
    cat_cols = df.select(pl.col(pl.Utf8)).columns
    all_cols = num_cols + cat_cols
    PALETTE = ["#3b82f6", "#22d3ee", "#a78bfa", "#f472b6", "#fbbf24", "#34d399", "#f87171"]

    def esc(s):
        return (str(s).replace("&", "&amp;").replace("<", "&lt;")
                .replace(">", "&gt;").replace('"', "&quot;"))

    chart_json = []  # (cid, section, plotly_json_str)

    def _register(fig, section, tall=False, col=None):
        fig.update_layout(
            template="plotly_dark", autosize=True,
            margin=dict(l=48, r=20, t=52, b=42),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#cbd5e1", size=12),
            title=dict(font=dict(size=14, color="#e5e7eb")),
            colorway=PALETTE, legend=dict(bgcolor="rgba(0,0,0,0)"),
            xaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
            yaxis=dict(gridcolor="rgba(148,163,184,0.12)"),
        )
        cid = "c%d" % len(chart_json)
        chart_json.append((cid, section, fig.to_json()))
        dc = (' data-col="%s"' % esc(col)) if col is not None else ""
        return '<div class="card"%s><div id="%s" class="plot%s"></div></div>' % (
            dc, cid, " tall" if tall else "")

    # ---- univariate charts (one card per column, tagged for filtering) -------
    uni_cards = []
    for col in cat_cols:
        vc = df_pandas[col].value_counts().reset_index()
        vc.columns = [col, "count"]
        uni_cards.append(_register(px.bar(vc.head(20), x=col, y="count",
                                          title=f"{col} — distribution"), "univariate", col=col))
    for col in num_cols:
        uni_cards.append(_register(px.histogram(df_pandas, x=col, title=f"{col} — histogram"),
                                   "univariate", col=col))
        uni_cards.append(_register(px.box(df_pandas, y=col, title=f"{col} — box plot"),
                                   "univariate", col=col))
    uni_grid = '<div class="chart-grid" id="uni-grid">' + "".join(uni_cards) + '</div>'

    # ---- multivariate (correlation heatmap) ----------------------------------
    figures_multivariate = []
    if len(num_cols) > 1:
        corr = df_pandas[num_cols].corr()
        hm = go.Figure(data=go.Heatmap(
            z=corr.values, x=list(corr.columns), y=list(corr.index),
            colorscale="RdBu", zmid=0, zmin=-1, zmax=1,
            text=corr.round(2).values, texttemplate="%{text}",
            hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>"))
        hm.update_layout(title="Correlation heatmap")
        figures_multivariate.append(hm)
    multi_body = ('<div class="chart-grid single">'
                  + "".join(_register(f, "multivariate", tall=True) for f in figures_multivariate)
                  + '</div>') if figures_multivariate else \
        '<p class="empty">Need at least two numeric columns for a correlation heatmap.</p>'

    # ---- embedded data for on-demand bivariate plotting ----------------------
    cap = 5000
    sub = df_pandas.head(cap)
    DATA = {}
    for c in num_cols:
        DATA[c] = [None if (v is None or (isinstance(v, float) and v != v)) else float(v)
                   for v in sub[c].tolist()]
    for c in cat_cols:
        DATA[c] = [None if v is None else str(v) for v in sub[c].tolist()]
    COLTYPES = {**{c: "num" for c in num_cols}, **{c: "cat" for c in cat_cols}}
    data_js = json.dumps(DATA).replace("</", "<\\/")
    coltypes_js = json.dumps(COLTYPES).replace("</", "<\\/")

    def _opts(cols, selected=None):
        return "".join('<option value="%s"%s>%s</option>'
                       % (esc(c), " selected" if c == selected else "", esc(c)) for c in cols)

    bi_x_default = num_cols[0] if num_cols else (all_cols[0] if all_cols else "")
    bi_y_default = (num_cols[1] if len(num_cols) > 1 else
                    (cat_cols[0] if cat_cols else (all_cols[0] if all_cols else "")))

    uni_controls = (
        '<div class="controls"><div class="ctrl"><label>Column</label>'
        '<select id="uni-select" onchange="filterUni(this.value)">'
        '<option value="__all__">All columns</option>' + _opts(all_cols) + '</select></div></div>')
    uni_body = uni_controls + uni_grid

    bi_body = (
        '<div class="controls">'
        '<div class="ctrl"><label>X axis</label><select id="bi-x">' + _opts(all_cols, bi_x_default) + '</select></div>'
        '<div class="ctrl"><label>Y axis</label><select id="bi-y">' + _opts(all_cols, bi_y_default) + '</select></div>'
        '<div class="ctrl"><label>Color / group</label><select id="bi-c">'
        '<option value="__none__">None</option>' + _opts(cat_cols) + '</select></div>'
        '<button class="btn" onclick="plotBi()">Plot</button></div>'
        '<div class="card"><div id="bi-plot" class="plot tall"></div></div>')

    # ---- KPIs ----------------------------------------------------------------
    total_cells = (df.height * df.width) or 1
    missing_cells = sum(df[c].null_count() for c in df.columns)
    try:
        dup_rows = int(df.is_duplicated().sum())
    except Exception:
        dup_rows = 0
    kpis = [
        ("Rows", f"{df.height:,}"), ("Columns", f"{df.width:,}"),
        ("Numeric", f"{len(num_cols)}"), ("Categorical", f"{len(cat_cols)}"),
        ("Missing", f"{missing_cells / total_cells:.1%}"), ("Duplicates", f"{dup_rows:,}"),
    ]
    kpi_html = "".join(
        '<div class="kpi"><div class="kpi-val">' + v + '</div><div class="kpi-lbl">' + k + '</div></div>'
        for k, v in kpis)

    # ---- data quality: single source of truth is mlpilot.quality ----
    from .quality import check_quality, grade as _grade
    qreport = check_quality(df)
    issues = [(i.severity, i.title, i.metric, i.detail) for i in qreport.issues]
    grade_colors = {"A": "#34d399", "B": "#a3e635", "C": "#fbbf24", "D": "#fb923c", "F": "#f87171"}
    dim_rows = "".join(
        '<div class="dim"><span class="dim-name">%s</span><div class="dim-bar">'
        '<i style="width:%.1f%%;background:%s"></i></div><b>%.1f</b></div>'
        % (d.capitalize(), v, grade_colors[_grade(v)], v) for d, v in qreport.dimensions.items())
    weakest = qreport.weakest_columns()
    weakest_html = ('<div class="score-weak">Weakest columns: ' + ", ".join(
        '%s <b style="color:%s">%.0f</b>' % (esc(c), grade_colors[_grade(s)], s) for c, s in weakest)
        + '</div>') if weakest else ""
    score_html = (
        '<div class="panel score-panel"><div class="score-main">'
        '<div class="score-num" style="color:%s">%.1f</div><div><div class="score-grade">Grade %s</div>'
        '<div class="score-sub">Data quality score (0-100)</div>%s</div></div>'
        '<div class="dims">%s</div></div>'
    ) % (grade_colors[qreport.grade], qreport.score, qreport.grade, weakest_html, dim_rows)

    sev_rank = {"high": 0, "medium": 1, "low": 2}
    issues.sort(key=lambda x: sev_rank[x[0]])
    cH = sum(1 for i in issues if i[0] == "high")
    cM = sum(1 for i in issues if i[0] == "medium")
    cL = sum(1 for i in issues if i[0] == "low")
    if issues:
        items = ""
        for sev, title, metric, detail in issues:
            items += (
                '<div class="q-item %s" data-sev="%s" onclick="this.classList.toggle(\'open\')">'
                '<div class="q-row"><span class="q-dot"></span>'
                '<span class="q-title">%s</span><span class="q-badge">%s</span>'
                '<span class="q-caret">&#9662;</span></div>'
                '<div class="q-detail">%s</div></div>'
            ) % (sev, sev, esc(title), esc(metric), esc(detail))
        chips = (
            '<button class="chip active" onclick="filterQ(\'all\',this)">All %d</button>'
            '<button class="chip" onclick="filterQ(\'high\',this)"><span class="sd high"></span>High %d</button>'
            '<button class="chip" onclick="filterQ(\'medium\',this)"><span class="sd medium"></span>Medium %d</button>'
            '<button class="chip" onclick="filterQ(\'low\',this)"><span class="sd low"></span>Low %d</button>'
        ) % (len(issues), cH, cM, cL)
        quality_html = (
            '<div class="panel"><div class="q-head"><h3>Data quality issues '
            '<span>(%d found)</span></h3><div class="q-filters">%s</div></div>'
            '<div class="q-list">%s</div></div>') % (len(issues), chips, items)
    else:
        quality_html = ('<div class="panel ok"><h3>&#10003; No major data quality '
                        'issues detected</h3></div>')

    preview_html = df_pandas.head(8).to_html(index=False, border=0, classes="preview")
    overview_body = (
        '<div class="kpi-row">' + kpi_html + '</div>' + score_html + quality_html +
        '<div class="panel"><h3>Data preview <span>(first 8 rows)</span></h3>'
        '<div class="table-wrap">' + preview_html + '</div></div>')

    topbar_bg = ""
    if background_image_path:
        try:
            with open(background_image_path, "rb") as fh:
                enc = base64.b64encode(fh.read()).decode()
            topbar_bg = ("background-image:linear-gradient(rgba(18,21,29,.85),rgba(18,21,29,.85)),"
                         "url('data:image/png;base64," + enc + "');background-size:cover;")
        except Exception:
            topbar_bg = ""

    specs_js = "{" + ",".join('"%s":%s' % (cid, js) for cid, _, js in chart_json) + "}"
    secmap_js = "{" + ",".join('"%s":"%s"' % (cid, sec) for cid, sec, _ in chart_json) + "}"

    css = """
:root{--bg:#0f1116;--panel:#161a22;--card:#1a1f2b;--border:#232a37;--text:#e5e7eb;--muted:#9aa4b2;--accent:#3b82f6;}
*{box-sizing:border-box}
body{margin:0;font-family:'Segoe UI',system-ui,Roboto,Helvetica,Arial,sans-serif;background:var(--bg);color:var(--text);}
.app{display:flex;min-height:100vh;}
.sidebar{width:232px;background:#12151d;border-right:1px solid var(--border);padding:18px 12px;transition:width .22s ease;overflow:hidden;position:sticky;top:0;height:100vh;}
.app.collapsed .sidebar{width:66px;}
.brand{display:flex;align-items:center;gap:10px;padding:6px 8px 20px;font-weight:700;font-size:18px;white-space:nowrap;}
.brand .logo{color:var(--accent);font-size:20px;}
.app.collapsed .brand-name{display:none;}
nav{display:flex;flex-direction:column;gap:4px;}
.nav-item{display:flex;align-items:center;gap:13px;padding:11px 12px;border-radius:10px;color:var(--muted);cursor:pointer;text-decoration:none;font-size:14px;white-space:nowrap;transition:background .15s,color .15s;}
.nav-item:hover{background:#1b2230;color:var(--text);}
.nav-item.active{background:var(--accent);color:#fff;}
.nav-item .ico{width:18px;text-align:center;font-size:15px;flex:none;}
.app.collapsed .nav-item .txt{display:none;}
.main{flex:1;min-width:0;display:flex;flex-direction:column;}
.topbar{display:flex;align-items:center;gap:16px;padding:16px 24px;border-bottom:1px solid var(--border);background:#12151d;position:sticky;top:0;z-index:10;}
.toggle{background:#1b2230;border:1px solid var(--border);color:var(--text);width:40px;height:40px;border-radius:10px;font-size:18px;cursor:pointer;flex:none;}
.toggle:hover{background:#232c3d;}
.title{font-size:18px;font-weight:700;}
.subtitle{font-size:13px;color:var(--muted);margin-top:2px;}
.content{padding:22px 24px;max-width:1600px;}
.section{display:none;}
.section.active{display:block;animation:fade .25s ease;}
@keyframes fade{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
h2{font-size:19px;margin:2px 0 18px;}
.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:14px;margin-bottom:22px;}
.kpi{background:linear-gradient(160deg,#1b2230,#161a22);border:1px solid var(--border);border-radius:14px;padding:18px;}
.kpi-val{font-size:26px;font-weight:700;color:#fff;}
.kpi-lbl{font-size:12px;color:var(--muted);margin-top:4px;text-transform:uppercase;letter-spacing:.05em;}
.panel{background:var(--panel);border:1px solid var(--border);border-radius:14px;padding:18px;margin-bottom:22px;}
.panel h3{margin:0 0 14px;font-size:15px;}
.panel h3 span{color:var(--muted);font-weight:400;font-size:13px;}
.panel.ok h3{color:#34d399;margin:0;}
.table-wrap{overflow-x:auto;}
table.preview{border-collapse:collapse;width:100%;font-size:13px;}
table.preview th{background:#1b2230;color:#cbd5e1;text-align:left;padding:9px 12px;position:sticky;top:0;}
table.preview td{padding:8px 12px;border-top:1px solid var(--border);color:#c7cdd8;white-space:nowrap;}
table.preview tr:hover td{background:#171c26;}
.controls{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-end;margin-bottom:18px;background:var(--panel);border:1px solid var(--border);border-radius:12px;padding:14px 16px;}
.ctrl{display:flex;flex-direction:column;gap:6px;}
.ctrl label{font-size:12px;color:var(--muted);text-transform:uppercase;letter-spacing:.04em;}
.controls select{background:#12151d;border:1px solid var(--border);color:var(--text);padding:9px 12px;border-radius:9px;font-size:14px;min-width:170px;}
.btn{background:var(--accent);border:none;color:#fff;padding:10px 20px;border-radius:9px;font-size:14px;cursor:pointer;height:39px;}
.btn:hover{background:#2f6fd6;}
.score-panel{display:flex;gap:32px;align-items:center;flex-wrap:wrap;}
.score-main{display:flex;align-items:center;gap:16px;min-width:220px;}
.score-num{font-size:46px;font-weight:800;line-height:1;}
.score-grade{font-size:16px;font-weight:700;}
.score-sub{font-size:12px;color:var(--muted);margin-top:4px;}
.score-weak{font-size:12px;color:var(--muted);margin-top:8px;}
.dims{flex:1;min-width:260px;display:grid;gap:10px;}
.dim{display:grid;grid-template-columns:110px 1fr 46px;align-items:center;gap:12px;font-size:13px;}
.dim-name{color:var(--muted);}
.dim-bar{height:8px;background:#232a37;border-radius:6px;overflow:hidden;}
.dim-bar i{display:block;height:100%;border-radius:6px;}
.dim b{text-align:right;font-weight:600;}
.q-head{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;}
.q-filters{display:flex;gap:8px;flex-wrap:wrap;}
.chip{display:inline-flex;align-items:center;gap:7px;background:#1b2230;border:1px solid var(--border);color:var(--muted);padding:6px 13px;border-radius:20px;font-size:12px;cursor:pointer;transition:.15s;}
.chip:hover{color:var(--text);}
.chip.active{background:var(--accent);color:#fff;border-color:var(--accent);}
.sd{width:8px;height:8px;border-radius:50%;display:inline-block;}
.sd.high{background:#f87171;}.sd.medium{background:#fbbf24;}.sd.low{background:#38bdf8;}
.q-list{display:flex;flex-direction:column;gap:8px;margin-top:14px;}
.q-item{border:1px solid var(--border);border-left:3px solid var(--muted);border-radius:10px;background:#141922;cursor:pointer;overflow:hidden;transition:border-color .15s;}
.q-item:hover{border-color:#2d3646;}
.q-item.high{border-left-color:#f87171;}.q-item.medium{border-left-color:#fbbf24;}.q-item.low{border-left-color:#38bdf8;}
.q-row{display:flex;align-items:center;gap:12px;padding:12px 14px;}
.q-dot{width:9px;height:9px;border-radius:50%;background:var(--muted);flex:none;}
.q-item.high .q-dot{background:#f87171;}.q-item.medium .q-dot{background:#fbbf24;}.q-item.low .q-dot{background:#38bdf8;}
.q-title{flex:1;font-size:14px;color:var(--text);}
.q-badge{background:#232c3d;color:#cbd5e1;padding:3px 11px;border-radius:20px;font-size:12px;white-space:nowrap;}
.q-caret{color:var(--muted);transition:transform .2s;flex:none;}
.q-item.open .q-caret{transform:rotate(180deg);}
.q-detail{max-height:0;opacity:0;padding:0 14px;color:var(--muted);font-size:13px;transition:max-height .2s ease,opacity .2s ease,padding .2s ease;}
.q-item.open .q-detail{max-height:160px;opacity:1;padding:0 14px 13px 38px;}
.chart-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(440px,1fr));gap:16px;}
.chart-grid.single{grid-template-columns:1fr;}
.card{background:var(--card);border:1px solid var(--border);border-radius:14px;padding:8px;box-shadow:0 1px 3px rgba(0,0,0,.3);transition:transform .15s,box-shadow .15s;}
.card:hover{transform:translateY(-2px);box-shadow:0 10px 26px rgba(0,0,0,.35);}
.plot{height:360px;width:100%;}
.plot.tall{height:560px;}
.empty{color:var(--muted);padding:44px;text-align:center;border:1px dashed var(--border);border-radius:14px;}
@media(max-width:760px){.sidebar{position:fixed;z-index:60;left:0;}.app.collapsed .sidebar{width:0;padding:0;border:none;}.content{padding:16px;}}
"""

    js = """
var SPECS=__SPECS__, SECMAP=__SECMAP__, RENDERED={};
var DATA=__DATA__, COLTYPES=__COLTYPES__, CO=["#3b82f6","#22d3ee","#a78bfa","#f472b6","#fbbf24","#34d399","#f87171"];
var biInited=false;
function renderSection(sec){
  Object.keys(SECMAP).forEach(function(cid){
    if(SECMAP[cid]===sec && !RENDERED[cid] && document.getElementById(cid)){
      var s=SPECS[cid];
      Plotly.newPlot(cid, s.data, s.layout, {responsive:true, displayModeBar:false});
      RENDERED[cid]=1;
    }
  });
}
function showSection(id, el){
  var s=document.querySelectorAll('.section');for(var i=0;i<s.length;i++){s[i].classList.remove('active');}
  document.getElementById(id).classList.add('active');
  var n=document.querySelectorAll('.nav-item');for(var j=0;j<n.length;j++){n[j].classList.remove('active');}
  if(el){el.classList.add('active');}
  renderSection(id);
  if(id==='bivariate' && !biInited){biInited=true; plotBi();}
  setTimeout(function(){window.dispatchEvent(new Event('resize'));},80);
}
function toggleSidebar(){
  document.getElementById('app').classList.toggle('collapsed');
  setTimeout(function(){window.dispatchEvent(new Event('resize'));},240);
}
function filterQ(sev, el){
  var chips=el.parentNode.querySelectorAll('.chip');for(var i=0;i<chips.length;i++){chips[i].classList.remove('active');}
  el.classList.add('active');
  var items=document.querySelectorAll('.q-item');
  for(var j=0;j<items.length;j++){items[j].style.display=(sev==='all'||items[j].dataset.sev===sev)?'':'none';}
}
function filterUni(v){
  var cards=document.querySelectorAll('#uni-grid .card');
  for(var i=0;i<cards.length;i++){cards[i].style.display=(v==='__all__'||cards[i].dataset.col===v)?'':'none';}
  setTimeout(function(){window.dispatchEvent(new Event('resize'));},60);
}
function _uniq(a){var o=[],s={};for(var i=0;i<a.length;i++){var v=a[i];if(v!==null&&v!==undefined&&!s[v]){s[v]=1;o.push(v);}}return o;}
function _baseLayout(t,xt,yt){return {title:t,template:'plotly_dark',paper_bgcolor:'rgba(0,0,0,0)',plot_bgcolor:'rgba(0,0,0,0)',font:{color:'#cbd5e1',size:12},margin:{l:55,r:20,t:52,b:48},colorway:CO,xaxis:{title:xt,gridcolor:'rgba(148,163,184,0.12)'},yaxis:{title:yt,gridcolor:'rgba(148,163,184,0.12)'}};}
function plotBi(){
  var x=document.getElementById('bi-x').value, y=document.getElementById('bi-y').value, c=document.getElementById('bi-c').value;
  if(!x||!y){return;}
  var tx=COLTYPES[x], ty=COLTYPES[y], traces=[], layout=_baseLayout(x+'  vs  '+y,x,y), k,i;
  if(tx==='num'&&ty==='num'){
    if(c&&c!=='__none__'){
      var gs=_uniq(DATA[c]).slice(0,10); layout.showlegend=true;
      for(k=0;k<gs.length;k++){var ix=[];for(i=0;i<DATA[c].length;i++){if(DATA[c][i]===gs[k])ix.push(i);}
        traces.push({type:'scatter',mode:'markers',name:String(gs[k]),marker:{size:6,color:CO[k%CO.length]},
          x:ix.map(function(i){return DATA[x][i];}),y:ix.map(function(i){return DATA[y][i];})});}
    } else { traces.push({type:'scatter',mode:'markers',marker:{size:6,color:CO[0]},x:DATA[x],y:DATA[y]}); }
  } else if(tx==='cat'&&ty==='num'){
    var g1=_uniq(DATA[x]).slice(0,30); layout.showlegend=false;
    for(k=0;k<g1.length;k++){var yy=[];for(i=0;i<DATA[x].length;i++){if(DATA[x][i]===g1[k])yy.push(DATA[y][i]);}
      traces.push({type:'box',name:String(g1[k]),y:yy});}
  } else if(tx==='num'&&ty==='cat'){
    var g2=_uniq(DATA[y]).slice(0,30); layout.showlegend=false;
    for(k=0;k<g2.length;k++){var xx=[];for(i=0;i<DATA[y].length;i++){if(DATA[y][i]===g2[k])xx.push(DATA[x][i]);}
      traces.push({type:'box',name:String(g2[k]),x:xx,orientation:'h'});}
  } else {
    var xs=_uniq(DATA[x]).slice(0,30), ys=_uniq(DATA[y]).slice(0,10); layout.barmode='stack'; layout.showlegend=true;
    for(k=0;k<ys.length;k++){var cnt=xs.map(function(xv){var m=0;for(i=0;i<DATA[x].length;i++){if(DATA[x][i]===xv&&DATA[y][i]===ys[k])m++;}return m;});
      traces.push({type:'bar',name:String(ys[k]),x:xs.map(String),y:cnt});}
    layout.yaxis.title='count';
  }
  Plotly.newPlot('bi-plot', traces, layout, {responsive:true, displayModeBar:false});
}
window.addEventListener('load', function(){ renderSection('overview'); });
"""
    js = (js.replace("__SPECS__", specs_js).replace("__SECMAP__", secmap_js)
          .replace("__DATA__", data_js).replace("__COLTYPES__", coltypes_js))

    nav = (
        "<a class='nav-item active' onclick=\"showSection('overview',this)\"><span class='ico'>▦</span><span class='txt'>Overview</span></a>"
        "<a class='nav-item' onclick=\"showSection('univariate',this)\"><span class='ico'>▮</span><span class='txt'>Univariate</span></a>"
        "<a class='nav-item' onclick=\"showSection('bivariate',this)\"><span class='ico'>◫</span><span class='txt'>Bivariate</span></a>"
        "<a class='nav-item' onclick=\"showSection('multivariate',this)\"><span class='ico'>▩</span><span class='txt'>Multivariate</span></a>")

    html_content = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1.0'>"
        "<title>EDA Dashboard</title>"
        "<script src='https://cdn.plot.ly/plotly-2.35.2.min.js'></script>"
        "<style>" + css + "</style></head><body>"
        "<div class='app' id='app'>"
        "<aside class='sidebar' id='sidebar'>"
        "<div class='brand'><span class='logo'>◧</span><span class='brand-name'>EDA&nbsp;Studio</span></div>"
        "<nav>" + nav + "</nav></aside>"
        "<div class='main'>"
        "<header class='topbar' style='" + topbar_bg + "'>"
        "<button class='toggle' onclick='toggleSidebar()' title='Toggle sidebar'>☰</button>"
        "<div><div class='title'>Exploratory Data Analysis</div>"
        "<div class='subtitle'>" + f"{df.height:,} rows &middot; {df.width:,} columns" + "</div></div>"
        "</header>"
        "<main class='content'>"
        "<section id='overview' class='section active'>" + overview_body + "</section>"
        "<section id='univariate' class='section'><h2>Univariate analysis</h2>" + uni_body + "</section>"
        "<section id='bivariate' class='section'><h2>Bivariate analysis</h2>" + bi_body + "</section>"
        "<section id='multivariate' class='section'><h2>Multivariate analysis</h2>" + multi_body + "</section>"
        "</main></div></div>"
        "<script>" + js + "</script></body></html>")

    save_dashboard(html_content)



def fix_json_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Detect and fix JSON-type columns in the Polars DataFrame."""
    print_section_header("Checking and fixing json types of columns")

    print("Detecting and fixing json types of columns if there are any")
    new_columns = []

    for col in df.columns:
        if df[col].dtype == pl.Utf8:  # Ensure column is a string type
            try:
                # Check if at least one non-null row is valid JSON
                sample_value = df[col].drop_nulls().filter(
                    df[col].drop_nulls().str.starts_with("{") & df[col].drop_nulls().str.ends_with("}")
                ).head(1)

                if len(sample_value) > 0:
                    # Convert the column into a struct by parsing JSON
                    df = df.with_columns(
                        pl.col(col).map_elements(lambda x: json.loads(x) if x else None).alias(col)
                    )

                    # Expand struct into separate columns
                    expanded_cols = df[col].struct.unnest().rename({k: f"{col}_{k}" for k in df[col].struct.fields})

                    # Drop original JSON column and merge expanded data
                    df = df.drop(col).hstack(expanded_cols)
                    print(f"✅ Fixed JSON column: {col}")

            except Exception as e:
                print(f"⚠️ Error processing column {col}: {e}")

    return df



def detect_and_mask_pii_polars(df: pl.DataFrame, sample_size: int = 10) -> pl.DataFrame:
    """
    Detects and masks PII in a Polars DataFrame.

    Args:
        df (pl.DataFrame): Input Polars DataFrame.
        sample_size (int): Number of rows to sample for PII detection.

    Returns:
        pl.DataFrame: DataFrame with masked PII columns added.
    """
    print_section_header("Checking for any PII types in columns and masking them")

    analyzer = _require("presidio_analyzer").AnalyzerEngine()
    anonymizer = _require("presidio_anonymizer").AnonymizerEngine()
    pii_columns: Dict[str, List[str]] = {}

    # Step 1: Detect PII columns using sampling. Only text columns can hold PII values such as
    # names, emails or phone numbers; numeric columns produce false positives (counts read as
    # "bank numbers"). Low-confidence matches are ignored.
    for col in [c for c, t in df.schema.items() if t == pl.Utf8]:
        col_data = df[col].drop_nulls()
        if len(col_data) == 0:
            continue
        sample = col_data.sample(min(sample_size, len(col_data)), seed=42)
        detected_types = set()

        for value in sample.to_list():
            results = analyzer.analyze(text=value, language='en')
            for r in results:
                if r.score >= 0.6:
                    detected_types.add(r.entity_type)

        if detected_types:
            pii_columns[col] = list(detected_types)

    # Print detected columns info or message if none found
    if pii_columns:
        print("Detected PII types in columns:")
        for col, types in pii_columns.items():
            print(f" - Column '{col}': {types}")
    else:
        print("No PII columns detected in the dataset.")

    # Step 2: Mask PII in detected columns
    df_dict = df.to_dict(as_series=False)  # Convert to dict for easy row-wise updates

    for col in pii_columns:
        masked_values = []
        for text in df_dict[col]:
            text = str(text) if text is not None else ""
            results = analyzer.analyze(text=text, language='en')
            if results:
                masked = anonymizer.anonymize(text=text, analyzer_results=results).text
                masked_values.append(masked)
            else:
                masked_values.append(text)

        df_dict[f"{col}_masked"] = masked_values

    return pl.DataFrame(df_dict)



@_quiet
def clean_data(df, background_image_path=None):
    """Main function to clean the data."""
    df = detect_column_types_and_process_text(df)
    df = handle_negative_values(df)
    df = replace_symbols_and_convert_to_float(df)
    df = fix_spelling_errors_in_columns(df)
    df = fix_spelling_errors_in_categorical(df)
    df = replace_symbols(df)

    df = handle_missing_values(df)
    df = handle_duplicates(df)
    check_cardinality(df)

    # df = remove_outliers(df)
    df = fix_skewness(df)
    df = check_multicollinearity(df)

    print_section_header("Enter target column (or press Enter to skip)")
    target_col = input("Enter the target column: ").strip()
    
    if target_col:
        if target_col in df.columns:
            df = check_and_handle_imbalance(df, target_col)
        else:
            print(f"⚠️ Warning: '{target_col}' not found in columns. Skipping imbalance handling.")
    else:
        print("ℹ️ Skipping target column–based imbalance check.")

    generate_dashboard(df, background_image_path=background_image_path)

    df = fix_json_columns(df)
    masked_df = detect_and_mask_pii_polars(df)
    df = save_cleaned_data(masked_df)
    return df


# `from mlpilot.cleaning import *` (and so `import mlpilot`) exports this module's own functions,
# not its imports (os, pl, pd, KNNImputer, ...).
__all__ = sorted(n for n, o in list(globals().items())
                 if not n.startswith("_") and callable(o) and getattr(o, "__module__", None) == __name__)
