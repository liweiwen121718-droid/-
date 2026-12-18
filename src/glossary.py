# -*- coding: utf-8 -*-
"""中英地学术语、缩写、地理区域与同义表达词表及查询扩展器。"""
import re
from typing import Dict, List, Set, Tuple

import jieba

# 词表条目：(中文表达, [英文等价词/缩写/同义表达列表], 类别)
# 类别：region(地理区域), term(专业术语), abbr(含缩写术语), process(过程/动作/通用地学词)
GLOSSARY_ENTRIES: List[Tuple[str, List[str], str]] = [
    # --- 地理区域与中文地名 ---
    ("青藏高原", ["Tibetan Plateau", "Qinghai-Tibet Plateau", "Tibet", "Xizang"], "region"),
    ("西藏", ["Tibet", "Tibetan", "Tibetan Plateau", "Xizang", "Qinghai-Tibet Plateau", "Gangdese"], "region"),
    ("青海湖", ["Qinghai Lake", "Lake Qinghai"], "region"),
    ("青海", ["Qinghai", "Qinghai-Tibet"], "region"),
    ("喜马拉雅", ["Himalaya", "Himalayas", "Himalayan"], "region"),
    ("珠穆朗玛峰", ["Mount Everest", "Everest", "Qomolangma"], "region"),
    ("北极", ["Arctic", "high latitude"], "region"),
    ("南极", ["Antarctic", "Antarctica"], "region"),
    ("格陵兰", ["Greenland"], "region"),
    ("黄河流域", ["Yellow River", "Huanghe"], "region"),
    ("黄河", ["Yellow River", "Huanghe"], "region"),
    ("长江流域", ["Yangtze River", "Yangtze", "Changjiang"], "region"),
    ("长江", ["Yangtze", "Changjiang"], "region"),
    ("中国", ["China", "Chinese"], "region"),
    ("台湾", ["Taiwan"], "region"),
    ("南海", ["South China Sea"], "region"),
    ("东海", ["East China Sea"], "region"),
    ("太平洋", ["Pacific", "Pacific Ocean"], "region"),
    ("大西洋", ["Atlantic", "Atlantic Ocean"], "region"),
    ("印度洋", ["Indian Ocean"], "region"),
    ("亚马逊", ["Amazon", "Amazonia", "Amazonian"], "region"),
    ("热带", ["tropical", "tropics"], "region"),
    ("全球", ["global", "worldwide"], "region"),
    ("高山", ["alpine", "high altitude", "mountain"], "region"),
    ("高原", ["plateau", "highland"], "region"),
    ("流域", ["basin", "watershed", "catchment"], "region"),

    # --- 缩写与别名展开 ---
    ("海表温度", ["sea surface temperature", "SST"], "abbr"),
    ("海面温度", ["sea surface temperature", "SST"], "abbr"),
    ("地表温度", ["land surface temperature", "LST"], "abbr"),
    ("土壤水分", ["soil moisture", "soil water content"], "abbr"),
    ("土壤湿度", ["soil moisture", "soil water content"], "abbr"),
    ("土壤含水量", ["soil water content", "soil moisture"], "abbr"),
    ("归一化植被指数", ["NDVI", "normalized difference vegetation index"], "abbr"),
    ("植被指数", ["vegetation index", "NDVI", "EVI"], "abbr"),
    ("叶面积指数", ["LAI", "leaf area index"], "abbr"),
    ("太阳诱导叶绿素荧光", ["SIF", "solar-induced chlorophyll fluorescence", "sun-induced fluorescence"], "abbr"),
    ("叶绿素荧光", ["chlorophyll fluorescence", "SIF"], "abbr"),
    ("合成孔径雷达", ["SAR", "synthetic aperture radar"], "abbr"),
    ("数字高程模型", ["DEM", "digital elevation model", "elevation"], "abbr"),
    ("海冰密集度", ["sea ice concentration", "SIC"], "abbr"),
    ("雪水当量", ["snow water equivalent", "SWE"], "abbr"),
    ("气溶胶光学厚度", ["AOD", "aerosol optical depth"], "abbr"),
    ("地上生物量", ["AGB", "aboveground biomass", "biomass"], "abbr"),
    ("土地利用与土地覆盖", ["LULC", "land use", "land cover"], "abbr"),
    ("土地覆盖", ["land cover", "LULC"], "abbr"),
    ("土地利用", ["land use", "LULC"], "abbr"),

    # --- 冰冻圈 ---
    ("冰冻圈", ["cryosphere", "cryospheric"], "term"),
    ("北极海冰", ["Arctic sea ice", "sea ice"], "term"),
    ("海冰", ["sea ice", "sea-ice"], "term"),
    ("积雪深度", ["snow depth", "snowpack"], "term"),
    ("积雪覆盖", ["snow cover", "snow-covered"], "term"),
    ("积雪", ["snow cover", "snow", "snowpack"], "term"),
    ("冰川质量平衡", ["glacier mass balance", "mass balance"], "term"),
    ("冰川物质平衡", ["glacier mass balance", "mass balance"], "term"),
    ("冰川", ["glacier", "glaciers", "glacial"], "term"),
    ("冰盖", ["ice sheet", "ice-sheet"], "term"),
    ("冰芯", ["ice core", "ice cores"], "term"),
    ("多年冻土", ["permafrost", "frozen ground"], "term"),
    ("冻土", ["permafrost", "frozen ground", "freeze-thaw"], "term"),

    # --- 海洋与水文 ---
    ("海洋酸化", ["ocean acidification", "pH", "carbonate"], "term"),
    ("海平面上升", ["sea level rise", "sea level", "sea-level"], "term"),
    ("海平面", ["sea level", "sea-level"], "term"),
    ("盐度", ["salinity", "sea surface salinity", "SSS"], "term"),
    ("叶绿素", ["chlorophyll", "chlorophyll-a"], "term"),
    ("珊瑚礁", ["coral reef", "coral reefs", "coral"], "term"),
    ("海洋", ["ocean", "marine", "sea"], "term"),
    ("地下水", ["groundwater", "aquifer"], "term"),
    ("地表径流", ["surface runoff", "runoff", "streamflow"], "term"),
    ("径流", ["runoff", "streamflow", "discharge"], "term"),
    ("蒸散发", ["evapotranspiration", "ET"], "term"),
    ("降水", ["precipitation", "rainfall"], "term"),
    ("降雨", ["rainfall", "precipitation"], "term"),
    ("水质", ["water quality"], "term"),
    ("湖泊", ["lake", "lakes", "pond", "ponds"], "term"),
    ("湿地", ["wetland", "wetlands"], "term"),
    ("水文", ["hydrology", "hydrological", "water"], "term"),

    # --- 气候、大气与碳循环 ---
    ("气候变化", ["climate change", "global warming", "climate variability"], "term"),
    ("全球变暖", ["global warming", "climate change"], "term"),
    ("大气气溶胶", ["aerosol", "aerosols", "AOD"], "term"),
    ("气溶胶", ["aerosol", "aerosols"], "term"),
    ("温室气体", ["greenhouse gas", "CO2", "methane"], "term"),
    ("二氧化碳", ["CO2", "carbon dioxide"], "term"),
    ("甲烷", ["methane", "CH4"], "term"),
    ("碳储量", ["carbon stock", "carbon storage", "biomass"], "term"),
    ("碳通量", ["carbon flux", "net ecosystem exchange", "NEE"], "term"),
    ("太阳辐射", ["solar radiation", "irradiance", "shortwave radiation"], "term"),
    ("风速", ["wind speed", "wind"], "term"),
    ("气温", ["air temperature", "temperature"], "term"),
    ("温度", ["temperature"], "term"),
    ("干旱", ["drought", "aridity"], "term"),
    ("古气候", ["paleoclimate", "palaeoclimate", "holocene", "pleistocene"], "term"),

    # --- 生态、土壤、地质与遥感 ---
    ("热带雨林", ["tropical forest", "rainforest", "tropical rainforest"], "term"),
    ("森林覆盖", ["forest cover", "forest", "tree cover"], "term"),
    ("生物多样性", ["biodiversity", "species richness", "species"], "term"),
    ("物种分布", ["species distribution", "occurrence", "biodiversity"], "term"),
    ("生物量", ["biomass", "AGB"], "term"),
    ("植被", ["vegetation", "canopy", "plant"], "term"),
    ("土壤有机碳", ["soil organic carbon", "SOC", "soil carbon"], "term"),
    ("土壤侵蚀", ["soil erosion", "erosion"], "term"),
    ("土壤", ["soil", "soils"], "term"),
    ("地震", ["earthquake", "seismic", "seismicity"], "term"),
    ("火山", ["volcano", "volcanic", "eruption"], "term"),
    ("滑坡", ["landslide", "landslides"], "term"),
    ("地质", ["geology", "geological", "lithology"], "term"),
    ("矿产", ["mineral", "metallogenic", "ore"], "term"),
    ("遥感", ["remote sensing", "satellite"], "term"),
    ("卫星", ["satellite", "MODIS", "Landsat", "Sentinel"], "term"),
    ("高程", ["elevation", "DEM", "topography"], "term"),
    ("地形", ["topography", "terrain", "DEM"], "term"),

    # --- 常见修饰/状态词 ---
    ("退化", ["degradation", "retreat", "loss", "decline"], "process"),
    ("变化", ["change", "variability", "trend", "dynamics"], "process"),
    ("监测", ["monitoring", "observation"], "process"),
    ("观测", ["observation", "observations", "measurement"], "process"),
    ("分布", ["distribution", "spatial distribution", "inventory"], "process"),
    ("清单", ["inventory", "catalog"], "process"),
    ("编目", ["inventory", "catalog"], "process"),
]

# 中文停用词（不参与检索扩展）
ZH_STOPWORDS: Set[str] = {
    "的", "与", "和", "及", "在", "中", "了", "对", "关于", "有关", "相关",
    "数据", "数据集", "资料", "记录", "研究", "分析", "调查", "以后", "以来",
    "年", "月", "日", "区域", "地区", "地方", "一些", "什么", "哪些", "查找",
}

# 构建按中文长度降序排列的词表，确保“青藏高原”优先于“高原”、“海表温度”优先于“温度”
_SORTED_ENTRIES = sorted(GLOSSARY_ENTRIES, key=lambda x: len(x[0]), reverse=True)
_ZH_TO_ENTRY: Dict[str, Tuple[List[str], str]] = {zh: (en_list, cat) for zh, en_list, cat in GLOSSARY_ENTRIES}

for zh, _, _ in GLOSSARY_ENTRIES:
    jieba.add_word(zh, freq=10000)

_EN_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_\-\.]*")
_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")


def extract_years(query: str) -> List[str]:
    """提取查询中的四位年份字符串。"""
    return _YEAR_RE.findall(query or "")


def expand_query(query: str) -> Dict[str, object]:
    """解析中英混合查询，返回词表命中的中文词、扩展英文表达及保留的英文词项。"""
    q = (query or "").strip()
    if not q:
        return {
            "raw_query": "",
            "matched_terms": [],
            "expanded_groups": [],
            "english_tokens": [],
            "years": [],
            "unmatched_zh": [],
        }

    # 1. 提取英文/数字 token（保留原始英文词和缩写如 SST / NDVI / Tibet）
    en_tokens = _EN_TOKEN_RE.findall(q)
    years = extract_years(q)

    # 2. 最长词表贪心匹配中文术语与地名
    remaining = q
    matched_terms: List[Dict[str, object]] = []
    expanded_groups: List[List[str]] = []

    for zh, en_list, cat in _SORTED_ENTRIES:
        if zh in remaining:
            matched_terms.append({"zh": zh, "en": en_list, "category": cat})
            expanded_groups.append(en_list)
            remaining = remaining.replace(zh, " ")

    # 3. 对剩余中文部分用 jieba 切分并检查是否有单字/双字补充命中
    unmatched_zh: List[str] = []
    zh_only = re.sub(r"[A-Za-z0-9_\-\.\s,，。；;、/]+", " ", remaining).strip()
    if zh_only:
        for tok in jieba.lcut(zh_only):
            tok = tok.strip()
            if not tok or tok in ZH_STOPWORDS:
                continue
            if tok in _ZH_TO_ENTRY:
                en_list, cat = _ZH_TO_ENTRY[tok]
                matched_terms.append({"zh": tok, "en": en_list, "category": cat})
                expanded_groups.append(en_list)
            else:
                unmatched_zh.append(tok)

    # 把英文原始 token（非纯年份）也作为独立检索组加入
    for tok in en_tokens:
        if tok not in years and len(tok) >= 2:
            expanded_groups.append([tok])

    return {
        "raw_query": q,
        "matched_terms": matched_terms,
        "expanded_groups": expanded_groups,
        "english_tokens": [t for t in en_tokens if t not in years],
        "years": years,
        "unmatched_zh": unmatched_zh,
    }
