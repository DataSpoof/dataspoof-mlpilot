// Interface languages. The English text is the key: t("Quick Start") gives the translation in the chosen
// language, or the English text when there is none yet, so a partly translated language still works.
// Hindi covers the navigation, sign-in, Home, Quick Start and Solutions; Marathi and Tamil cover the
// navigation and main actions. To add a language: add it to LANGS and a dictionary to DICT; have a native
// speaker review it before shipping (docs/enterprise/languages.md).
import { useSyncExternalStore } from "react";
import { Languages } from "lucide-react";

export const LANGS = [
  { code: "en", label: "English" },
  { code: "hi", label: "हिन्दी" },
  { code: "mr", label: "मराठी" },
  { code: "ta", label: "தமிழ்" },
] as const;
export type Lang = (typeof LANGS)[number]["code"];

const NAV_HI: Record<string, string> = {
  "Home": "होम", "Quick Start": "त्वरित शुरुआत", "Solutions": "समाधान", "Projects": "प्रोजेक्ट", "Datasets": "डेटासेट",
  "Workspace": "कार्यक्षेत्र", "Notebooks": "नोटबुक", "SQL Editor": "SQL एडिटर", "Python Console": "पायथन कंसोल",
  "Data Explorer": "डेटा एक्सप्लोरर", "Experiments": "प्रयोग", "Pipelines": "पाइपलाइन", "Intelligent Execution": "स्मार्ट निष्पादन",
  "AutoML": "AutoML", "Models": "मॉडल", "Model Registry": "मॉडल रजिस्ट्री", "Model Compare": "मॉडल तुलना", "Model Serving": "मॉडल सर्विंग",
  "Deployments": "डिप्लॉयमेंट", "Overview": "अवलोकन", "Deploy Model": "मॉडल डिप्लॉय करें", "Deployment Registry": "डिप्लॉयमेंट रजिस्ट्री",
  "Release & Rollback": "रिलीज़ और रोलबैक", "A/B Testing": "A/B परीक्षण", "Batch Jobs": "बैच जॉब",
  "Monitoring": "निगरानी", "Model Monitoring": "मॉडल निगरानी", "Data Monitoring": "डेटा निगरानी", "Drift Detection": "ड्रिफ्ट पहचान",
  "Alerts & Incidents": "अलर्ट और घटनाएँ", "Data Lake": "डेटा लेक", "Compute": "कंप्यूट", "Compute Overview": "कंप्यूट अवलोकन",
  "Clusters": "क्लस्टर", "Jobs": "जॉब", "Scheduling": "शेड्यूलिंग", "Images & Environments": "इमेज और एनवायरनमेंट",
  "Cost & Usage": "लागत और उपयोग", "Governance": "गवर्नेंस", "Audit Log": "ऑडिट लॉग", "Settings": "सेटिंग्स",
  "AutoBI": "AutoBI", "BI Overview": "BI अवलोकन", "Interactive Analysis": "इंटरैक्टिव विश्लेषण", "BI Reports": "BI रिपोर्ट",
  "Saved Dashboards": "सहेजे गए डैशबोर्ड", "Model Performance Dashboards": "मॉडल प्रदर्शन डैशबोर्ड", "ML Engines": "ML इंजन",
  "Sign out": "साइन आउट", "Language": "भाषा", "Search datasets, projects, models, pipelines…": "डेटासेट, प्रोजेक्ट, मॉडल, पाइपलाइन खोजें…",
  "Enterprise Data Science Platform": "एंटरप्राइज़ डेटा साइंस प्लेटफ़ॉर्म",
};

const HI: Record<string, string> = {
  ...NAV_HI,
  // sign-in
  "Sign in": "साइन इन करें", "Paste your API token to open the console.": "कंसोल खोलने के लिए अपना API टोकन चिपकाएँ।",
  "API token": "API टोकन", "Need help?": "सहायता चाहिए?",
  // home
  "Good morning": "सुप्रभात", "Good afternoon": "नमस्कार", "Good evening": "शुभ संध्या",
  "Upload a dataset": "डेटासेट अपलोड करें", "CSV, Excel or Parquet": "CSV, Excel या Parquet",
  "Train with AutoPilot": "AutoPilot से मॉडल बनाएँ", "Describe the goal in words": "अपना लक्ष्य शब्दों में लिखें",
  "Open a notebook": "नोटबुक खोलें", "Python, with your data loaded": "आपके डेटा के साथ पायथन",
  "Explore with AutoBI": "AutoBI से जानकारी पाएँ", "Charts and answers, no code": "चार्ट और जवाब, बिना कोड",
  // quick start
  "From a raw file to answers, in one go": "कच्ची फ़ाइल से जवाब तक, एक ही बार में",
  "Upload your data and MLPilot gives you a cleaned dataset, a management dashboard and a working prediction model, all on your own server.":
    "अपना डेटा अपलोड करें: MLPilot आपको साफ़ डेटासेट, प्रबंधन डैशबोर्ड और काम करने वाला पूर्वानुमान मॉडल देता है, सब आपके अपने सर्वर पर।",
  "Cleaned data": "साफ़ डेटा", "Missing values, duplicates, typos and outliers fixed": "खाली मान, डुप्लिकेट, वर्तनी की गलतियाँ और असामान्य मान ठीक",
  "Management dashboard": "प्रबंधन डैशबोर्ड", "KPIs and charts, before and after cleaning": "सफ़ाई से पहले और बाद के KPI और चार्ट",
  "Prediction model": "पूर्वानुमान मॉडल", "Trained, tested and saved in the registry": "प्रशिक्षित, परखा हुआ और रजिस्ट्री में सहेजा गया",
  "Your data": "आपका डेटा", "Drop a CSV, Excel or Parquet file here": "CSV, Excel या Parquet फ़ाइल यहाँ छोड़ें", "or": "या",
  "Choose a file": "फ़ाइल चुनें", "Uploading…": "अपलोड हो रहा है…", "or use data you already uploaded": "या पहले से अपलोड किया डेटा चुनें",
  "Pick a dataset…": "डेटासेट चुनें…", "What should the model predict?": "मॉडल किसका पूर्वानुमान लगाए?",
  "Don't build a model (data and dashboard only)": "मॉडल न बनाएँ (केवल डेटा और डैशबोर्ड)",
  "Clean, build the dashboard and train the model": "साफ़ करें, डैशबोर्ड बनाएँ और मॉडल प्रशिक्षित करें",
  "Clean and build the dashboard": "साफ़ करें और डैशबोर्ड बनाएँ", "Upload or pick a dataset first.": "पहले डेटासेट अपलोड करें या चुनें।",
  // solutions
  "Ready-made answers to the questions finance, retail, healthcare and manufacturing teams ask most. Try one on sample data, then bring your own file.":
    "फ़ाइनेंस, रिटेल, हेल्थकेयर और मैन्युफैक्चरिंग टीमों के सबसे आम सवालों के तैयार समाधान। पहले नमूना डेटा पर आज़माएँ, फिर अपनी फ़ाइल लाएँ।",
  "Try it on sample data": "नमूना डेटा पर आज़माएँ", "Use my data": "मेरा डेटा इस्तेमाल करें", "All": "सभी",
  "Finance": "फ़ाइनेंस", "Retail": "रिटेल", "Healthcare": "हेल्थकेयर", "Manufacturing": "मैन्युफैक्चरिंग",
  "Columns it needs": "ज़रूरी कॉलम", "What you do with it": "इससे आप क्या करेंगे",
};

const MR: Record<string, string> = {
  "Home": "मुख्यपृष्ठ", "Quick Start": "झटपट सुरुवात", "Solutions": "उपाय", "Projects": "प्रकल्प", "Datasets": "डेटासेट",
  "Workspace": "कार्यक्षेत्र", "Experiments": "प्रयोग", "Models": "मॉडेल", "Deployments": "डिप्लॉयमेंट", "Overview": "आढावा",
  "Monitoring": "देखरेख", "Data Lake": "डेटा लेक", "Governance": "प्रशासन", "Audit Log": "ऑडिट लॉग", "Settings": "सेटिंग्ज",
  "Sign in": "साइन इन करा", "Sign out": "साइन आउट", "Language": "भाषा", "API token": "API टोकन",
  "Upload a dataset": "डेटासेट अपलोड करा", "Choose a file": "फाइल निवडा", "Try it on sample data": "नमुना डेटावर वापरून पहा",
  "Use my data": "माझा डेटा वापरा", "All": "सर्व", "Finance": "वित्त", "Retail": "किरकोळ विक्री", "Healthcare": "आरोग्यसेवा",
  "Manufacturing": "उत्पादन", "Good morning": "सुप्रभात", "Good afternoon": "नमस्कार", "Good evening": "शुभ संध्याकाळ",
};

const TA: Record<string, string> = {
  "Home": "முகப்பு", "Quick Start": "விரைவுத் தொடக்கம்", "Solutions": "தீர்வுகள்", "Projects": "திட்டங்கள்", "Datasets": "தரவுத்தொகுப்புகள்",
  "Workspace": "பணியிடம்", "Experiments": "சோதனைகள்", "Models": "மாதிரிகள்", "Deployments": "வெளியீடுகள்", "Overview": "கண்ணோட்டம்",
  "Monitoring": "கண்காணிப்பு", "Data Lake": "தரவு ஏரி", "Governance": "நிர்வாகம்", "Audit Log": "தணிக்கைப் பதிவு", "Settings": "அமைப்புகள்",
  "Sign in": "உள்நுழைக", "Sign out": "வெளியேறு", "Language": "மொழி", "API token": "API டோக்கன்",
  "Upload a dataset": "தரவுத்தொகுப்பைப் பதிவேற்று", "Choose a file": "கோப்பைத் தேர்ந்தெடு", "Try it on sample data": "மாதிரித் தரவில் முயற்சிக்கவும்",
  "Use my data": "என் தரவைப் பயன்படுத்து", "All": "அனைத்தும்", "Finance": "நிதி", "Retail": "சில்லறை விற்பனை", "Healthcare": "சுகாதாரம்",
  "Manufacturing": "உற்பத்தி", "Good morning": "காலை வணக்கம்", "Good afternoon": "மதிய வணக்கம்", "Good evening": "மாலை வணக்கம்",
};

const DICT: Record<Lang, Record<string, string>> = { en: {}, hi: HI, mr: MR, ta: TA };
const KEY = "mlpilot_lang";
const listeners = new Set<() => void>();

function initial(): Lang {
  try {
    const saved = localStorage.getItem(KEY) as Lang | null;
    if (saved && saved in DICT) return saved;
  } catch { /* storage blocked */ }
  return "en";
}
let current: Lang = initial();
if (typeof document !== "undefined") document.documentElement.lang = current;

export function setLang(l: Lang) {
  current = l;
  try { localStorage.setItem(KEY, l); } catch { /* storage blocked */ }
  document.documentElement.lang = l;
  listeners.forEach((f) => f());
}

export function translate(text: string, lang: Lang = current): string {
  return DICT[lang]?.[text] ?? text;
}

/** The translator for the chosen language; components re-render when it changes. */
export function useT() {
  const lang = useSyncExternalStore((cb) => { listeners.add(cb); return () => listeners.delete(cb); }, () => current, () => current);
  return Object.assign((text: string) => translate(text, lang), { lang });
}

export function LanguagePicker({ dark = false }: { dark?: boolean }) {
  const t = useT();
  return (
    <label className={dark ? "press hidden h-9 items-center gap-1 rounded-lg px-1.5 text-slate-300 hover:bg-white/[0.07] sm:flex" : "inline-flex items-center gap-1.5 text-[13px] text-ink-600"}>
      <Languages className="h-[18px] w-[18px]" aria-hidden />
      <span className="sr-only">{t("Language")}</span>
      <select aria-label={t("Language")} value={t.lang} onChange={(e) => setLang(e.target.value as Lang)}
        className={dark ? "cursor-pointer bg-transparent text-[13px] outline-none [&>option]:text-ink-900" : "rounded-lg border border-line bg-white px-2 py-1 text-[13px]"}>
        {LANGS.map((l) => <option key={l.code} value={l.code}>{l.label}</option>)}
      </select>
    </label>
  );
}
