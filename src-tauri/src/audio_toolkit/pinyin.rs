//! Pure-Rust Mandarin Pinyin phonetic fuzzy matcher for CJK custom words.
//!
//! Chinese ASR output has no whitespace between words, and ASCII Soundex cannot
//! score Han characters. This module maps common Simplified Chinese characters
//! to toneless Mandarin Pinyin syllables and performs conservative sliding-window
//! phonetic replacement for custom words of 3+ Han characters (preventing the
//! high false-positive collision rate of 1–2 character homophones).

use std::collections::HashMap;

use once_cell::sync::Lazy;
use strsim::levenshtein;

/// Minimum Han character count required for automatic CJK phonetic fuzzy
/// replacement. 1–2 character Chinese terms have too many everyday homophones
/// (e.g. "你好" vs "你号", "公司" vs "公式") and are intentionally skipped here.
pub const MIN_CJK_FUZZY_CHARS: usize = 3;

/// Conservative upper bound on average per-syllable phonetic distance so high
/// caller thresholds cannot trigger spurious replacements on unrelated phrases.
const MAX_CJK_AVG_DISTANCE: f64 = 0.35;

/// Compact syllable -> Simplified Chinese characters table covering high-frequency
/// daily, technical, AI, and product vocabulary.
const PINYIN_GROUPS: &[(&str, &str)] = &[
    ("a", "阿啊呵腌"),
    ("ai", "爱哀埃挨矮艾碍癌蔼"),
    ("an", "安按案暗岸氨胺鞍"),
    ("ang", "昂肮"),
    ("ao", "奥傲熬澳凹袄翱"),
    ("ba", "把八吧巴爸拔坝霸罢芭疤靶"),
    ("bai", "白百摆败拜柏掰"),
    ("ban", "版办半班板搬伴扮斑颁绊瓣"),
    ("bang", "帮榜绑棒邦傍磅"),
    ("bao", "包保报宝抱爆暴薄饱剥堡胞豹"),
    ("bei", "被北备倍背杯悲碑卑贝辈"),
    ("ben", "本奔苯笨"),
    ("beng", "崩泵蹦"),
    ("bi", "比必笔币闭避壁毕逼鼻彼碧蔽弊"),
    ("bian", "编变边便辩遍辨鞭扁贬"),
    ("biao", "标表飙"),
    ("bie", "别憋瘪"),
    ("bin", "宾滨斌频"),
    ("bing", "并病冰兵柄饼秉"),
    ("bo", "播波博伯拨泊薄搏勃驳玻"),
    ("bu", "不部步布补捕怖簿哺"),
    ("ca", "擦"),
    ("cai", "才采材财菜彩裁猜踩"),
    ("can", "参残餐灿惨惭"),
    ("cang", "仓藏苍舱"),
    ("cao", "操草槽曹"),
    ("ce", "测策侧册厕"),
    ("ceng", "层曾蹭"),
    ("cha", "查差插茶察叉刹岔"),
    ("chai", "拆柴差"),
    ("chan", "产禅阐缠产颤铲"),
    ("chang", "长常场厂唱畅倡肠尝偿"),
    ("chao", "超朝潮炒抄吵巢嘲"),
    ("che", "车撤彻扯澈"),
    ("chen", "陈沉晨尘臣称衬趁"),
    ("cheng", "成程城承称乘诚呈惩撑澄"),
    ("chi", "持吃迟池尺齿赤斥驰翅"),
    ("chong", "充重冲崇虫宠"),
    ("chou", "抽愁筹丑臭酬稠"),
    ("chu", "出初处除触楚储厨础畜"),
    ("chuan", "传穿船串川喘"),
    ("chuang", "创窗床闯"),
    ("chui", "吹垂锤炊"),
    ("chun", "春纯唇醇蠢"),
    ("chuo", "戳"),
    ("ci", "次此词辞磁刺慈瓷赐"),
    ("cong", "从聪丛匆葱"),
    ("cou", "凑"),
    ("cu", "粗促醋簇"),
    ("cuan", "窜篡"),
    ("cui", "催脆翠摧粹"),
    ("cun", "存村寸"),
    ("cuo", "错措搓挫"),
    ("da", "大打达答搭"),
    ("dai", "代带待戴贷袋呆怠"),
    ("dan", "单但担弹淡旦蛋胆诞氮"),
    ("dang", "当档党挡荡"),
    ("dao", "到道导倒岛刀盗稻悼"),
    ("de", "的得德"),
    ("deng", "等登灯邓凳"),
    ("di", "的地第低底递抵帝弟敌滴迪"),
    ("dian", "点电店典垫颠淀殿"),
    ("diao", "调掉吊雕钓"),
    ("die", "叠跌蝶碟爹"),
    ("ding", "定顶订丁盯钉鼎"),
    ("diu", "丢"),
    ("dong", "动东懂冬董冻洞"),
    ("dou", "都豆斗抖陡"),
    ("du", "度读独毒督堵赌杜肚渡"),
    ("duan", "端段短断锻"),
    ("dui", "对队堆兑"),
    ("dun", "顿盾吨蹲"),
    ("duo", "多夺朵躲堕舵"),
    ("e", "额恶俄饿鹅遏厄"),
    ("en", "恩嗯"),
    ("er", "而二尔耳儿"),
    ("fa", "发法罚乏阀"),
    ("fan", "反返翻范犯繁凡烦饭泛番"),
    ("fang", "方放防房访仿芳妨"),
    ("fei", "非费飞废肥肺"),
    ("fen", "分份粉纷奋愤氛"),
    ("feng", "风封峰丰锋缝奉疯"),
    ("fo", "佛"),
    ("fou", "否"),
    ("fu", "服复付附负副富复府符扶幅福父妇腐敷"),
    ("ga", "咖尬"),
    ("gai", "改该盖概钙"),
    ("gan", "感干敢甘杆肝赶"),
    ("gang", "刚岗港钢纲杠"),
    ("gao", "高告稿搞膏"),
    ("ge", "个各格歌割隔哥革阁"),
    ("gei", "给"),
    ("gen", "跟根"),
    ("geng", "更耕梗"),
    ("gong", "工公功共供攻宫贡弓"),
    ("gou", "构购够勾沟狗"),
    ("gu", "古固故股估谷骨顾鼓孤"),
    ("gua", "挂瓜刮寡"),
    ("guai", "怪乖拐"),
    ("guan", "关管观官馆贯冠惯"),
    ("guang", "光广逛"),
    ("gui", "规归贵轨柜鬼硅"),
    ("gun", "滚"),
    ("guo", "国过果锅郭"),
    ("ha", "哈"),
    ("hai", "还海害孩"),
    ("han", "汉含寒喊汗韩焊"),
    ("hang", "行航杭"),
    ("hao", "好号毫豪耗浩"),
    ("he", "和合核何河喝盒赫荷贺"),
    ("hei", "黑"),
    ("hen", "很恨痕狠"),
    ("heng", "横衡恒"),
    ("hong", "红宏洪轰虹鸿"),
    ("hou", "后候厚猴喉"),
    ("hu", "互护呼户湖胡虎糊忽弧"),
    ("hua", "化话画花划华滑"),
    ("huai", "坏怀淮"),
    ("huan", "换环还缓欢患唤幻"),
    ("huang", "黄慌皇荒晃谎"),
    ("hui", "会回汇恢灰毁挥绘辉慧"),
    ("hun", "混婚魂昏"),
    ("huo", "或活火货获伙豁"),
    (
        "ji",
        "机及基极级集计记际即继技济纪既激季寄剂击绩迹籍寂挤肌鸡",
    ),
    ("jia", "加家价架假甲佳夹驾"),
    ("jian", "件建间见简检减兼监坚健渐尖践鉴键剑肩艰"),
    ("jiang", "将讲降江奖疆浆"),
    ("jiao", "交教较叫角焦脚胶觉校"),
    ("jie", "接结解界节阶借介街截洁届杰姐"),
    ("jin", "进金近今仅紧尽禁劲津晋"),
    ("jing", "经精京境景净静镜竞警径晶惊"),
    ("jiong", "窘"),
    ("jiu", "就久九旧究救酒纠"),
    ("ju", "具据局举句距居聚剧拒俱"),
    ("juan", "卷捐倦"),
    ("jue", "决觉绝掘角"),
    ("jun", "均军君俊菌"),
    ("ka", "卡咖"),
    ("kai", "开凯"),
    ("kan", "看刊勘砍"),
    ("kang", "抗康慷"),
    ("kao", "考靠烤"),
    ("ke", "可科克客刻课颗壳渴"),
    ("ken", "肯恳啃"),
    ("keng", "坑"),
    ("kong", "空控恐孔"),
    ("kou", "口扣"),
    ("ku", "库苦酷哭裤"),
    ("kua", "跨夸"),
    ("kuai", "快块会"),
    ("kuan", "宽款"),
    ("kuang", "框况矿狂"),
    ("kui", "亏馈愧"),
    ("kun", "困昆"),
    ("kuo", "扩括阔"),
    ("la", "拉啦辣蜡"),
    ("lai", "来赖"),
    ("lan", "蓝栏览兰拦懒烂"),
    ("lang", "浪朗狼廊"),
    ("lao", "老劳牢捞"),
    ("le", "了乐勒"),
    ("lei", "类累雷泪"),
    ("leng", "冷愣"),
    ("li", "理力立里历利离例励丽礼粒李璃"),
    ("lian", "连联练链脸廉恋"),
    ("liang", "量两亮良粮凉辆梁"),
    ("liao", "料聊疗辽了"),
    ("lie", "列裂烈猎"),
    ("lin", "临林邻淋"),
    ("ling", "领令零灵另龄凌铃"),
    ("liu", "流留六刘浏览"),
    ("long", "龙隆笼拢"),
    ("lou", "楼漏露"),
    ("lu", "路录陆露律绿鲁炉"),
    ("luan", "乱卵"),
    ("lue", "略"),
    ("lun", "论轮伦"),
    ("luo", "落逻络罗裸"),
    ("lv", "率绿滤旅律铝"),
    ("ma", "马码吗妈麻骂"),
    ("mai", "买麦卖脉迈埋"),
    ("man", "满慢漫曼蛮"),
    ("mang", "忙盲茫"),
    ("mao", "毛贸冒貌猫帽"),
    ("me", "么"),
    ("mei", "没每美媒梅妹眉枚"),
    ("men", "门们闷"),
    ("meng", "梦蒙猛盟"),
    ("mi", "密米迷秘蜜"),
    ("mian", "面免棉眠"),
    ("miao", "秒描妙苗庙"),
    ("mie", "灭"),
    ("min", "民敏"),
    ("ming", "明名命鸣"),
    ("mo", "模默磨末膜魔摸莫墨"),
    ("mou", "某谋"),
    ("mu", "目木母幕牧慕"),
    ("na", "那拿纳哪"),
    ("nai", "耐奶乃"),
    ("nan", "难南男"),
    ("nang", "囊"),
    ("nao", "脑闹"),
    ("ne", "呢"),
    ("nei", "内"),
    ("nen", "嫩"),
    ("neng", "能"),
    ("ni", "你拟逆泥尼"),
    ("nian", "年念粘"),
    ("niang", "娘酿"),
    ("niao", "鸟"),
    ("nie", "捏"),
    ("nin", "您"),
    ("ning", "宁凝"),
    ("niu", "牛扭纽"),
    ("nong", "农浓弄"),
    ("nu", "努怒奴"),
    ("nuan", "暖"),
    ("nuo", "诺挪"),
    ("nv", "女"),
    ("o", "哦噢"),
    ("ou", "欧偶"),
    ("pa", "怕爬帕"),
    ("pai", "排拍派牌"),
    ("pan", "盘判盼攀"),
    ("pang", "旁庞胖"),
    ("pao", "跑泡抛炮"),
    ("pei", "配培赔陪"),
    ("pen", "喷盆"),
    ("peng", "碰朋膨彭"),
    ("pi", "批皮匹疲辟"),
    ("pian", "片偏篇骗"),
    ("piao", "票飘漂"),
    ("pie", "撇"),
    ("pin", "品频拼贫"),
    ("ping", "平评屏凭瓶"),
    ("po", "破迫坡颇"),
    ("pu", "普铺谱扑葡"),
    ("qi", "起其期企气器奇启七弃齐契棋欺骑漆"),
    ("qia", "恰卡"),
    ("qian", "前千签浅潜牵迁欠嵌"),
    ("qiang", "强抢墙腔枪"),
    ("qiao", "桥巧敲悄乔"),
    ("qie", "切且窃"),
    ("qin", "亲勤侵琴"),
    ("qing", "请清情轻青庆倾"),
    ("qiong", "穷"),
    ("qiu", "求球秋"),
    ("qu", "去区取曲驱趋趣渠"),
    ("quan", "全权圈劝泉拳"),
    ("que", "确缺却雀"),
    ("qun", "群裙"),
    ("ran", "然燃染"),
    ("rang", "让壤"),
    ("rao", "绕扰"),
    ("re", "热惹"),
    ("ren", "人任认忍刃"),
    ("reng", "仍扔"),
    ("ri", "日"),
    ("rong", "容融荣"),
    ("rou", "柔肉"),
    ("ru", "如入乳辱"),
    ("ruan", "软"),
    ("rui", "锐瑞"),
    ("run", "润"),
    ("ruo", "若弱"),
    ("sa", "撒洒"),
    ("sai", "赛塞"),
    ("san", "三散伞"),
    ("sang", "丧桑"),
    ("sao", "扫骚"),
    ("se", "色涩"),
    ("sen", "森"),
    ("sha", "杀沙傻"),
    ("shai", "筛晒"),
    ("shan", "山删善闪擅善扇"),
    ("shang", "上商伤尚赏"),
    ("shao", "少烧稍哨"),
    ("she", "设社涉射摄舍蛇"),
    ("shen", "深身神审申伸甚肾"),
    ("sheng", "生声升省胜圣剩盛"),
    ("shi", "是时实事使世十市式识视师试示适始施失石室食势史士"),
    ("shou", "手收受首授守售瘦寿"),
    ("shu", "数书输术属树述熟舒束暑疏鼠"),
    ("shua", "刷耍"),
    ("shuai", "率衰帅甩"),
    ("shuan", "栓"),
    ("shuang", "双爽"),
    ("shui", "水税谁睡"),
    ("shun", "顺瞬"),
    ("shuo", "说硕"),
    ("si", "思四司私死丝似斯寺"),
    ("song", "送松宋颂"),
    ("sou", "搜"),
    ("su", "速素诉苏宿塑俗肃"),
    ("suan", "算酸"),
    ("sui", "随岁碎虽"),
    ("sun", "损孙"),
    ("suo", "所缩索锁"),
    ("ta", "他她它塔踏"),
    ("tai", "台态太抬泰"),
    ("tan", "谈探炭弹叹坦滩贪"),
    ("tang", "糖堂汤躺唐"),
    ("tao", "套讨逃陶"),
    ("te", "特"),
    ("teng", "腾疼"),
    ("ti", "提体题替梯踢"),
    ("tian", "天田添甜填"),
    ("tiao", "条调跳挑"),
    ("tie", "贴铁"),
    ("ting", "听停挺庭厅"),
    ("tong", "同通统痛铜童"),
    ("tou", "头投透偷"),
    ("tu", "图突土途涂吐兔"),
    ("tuan", "团"),
    ("tui", "推退腿"),
    ("tun", "吞"),
    ("tuo", "托脱拖妥拓"),
    ("wa", "挖瓦娃"),
    ("wai", "外歪"),
    ("wan", "完万晚玩弯碗湾"),
    ("wang", "网望王往忘旺"),
    ("wei", "为位微维未卫围违威味伟委伪尾唯胃"),
    ("wen", "文问稳温闻纹吻"),
    ("weng", "翁"),
    ("wo", "我握窝卧"),
    ("wu", "无五物务误武舞午屋污悟雾"),
    ("xi", "系西息习细喜洗吸稀戏析席袭悉锡"),
    ("xia", "下夏吓狭霞"),
    ("xian", "现先线限显险献县鲜闲贤"),
    ("xiang", "向想项相像响详香享箱乡"),
    ("xiao", "小效消校笑销晓"),
    ("xie", "写些协谢鞋斜械泄"),
    ("xin", "新心信薪欣辛"),
    ("xing", "行性型形星兴幸醒姓"),
    ("xiong", "兄胸雄熊"),
    ("xiu", "修休秀袖"),
    ("xu", "需许续序虚须徐"),
    ("xuan", "选宣旋悬"),
    ("xue", "学雪血削"),
    ("xun", "训迅寻循讯"),
    ("ya", "压亚牙雅押鸭"),
    ("yan", "研言演严验眼延沿颜盐烟燕"),
    ("yang", "样养阳洋央扬氧"),
    ("yao", "要药邀遥摇腰咬"),
    ("ye", "也业页夜野叶液"),
    ("yi", "一以已意义异易依医艺移亿译议益疑遗仪宜抑"),
    ("yin", "因音引印银隐饮"),
    ("ying", "应影营硬迎赢英映"),
    ("yong", "用永拥勇泳"),
    ("you", "有由又优油游友右邮诱犹"),
    ("yu", "与于语育预遇域余宇雨玉羽鱼愈喻"),
    ("yuan", "元原员院远愿源园圆援"),
    ("yue", "月约越阅跃粤"),
    ("yun", "云运允匀孕"),
    ("za", "杂砸"),
    ("zai", "在再载灾栽"),
    ("zan", "赞暂咱"),
    ("zang", "藏脏葬"),
    ("zao", "造早遭噪燥糟"),
    ("ze", "则责择泽"),
    ("zen", "怎"),
    ("zeng", "增曾赠"),
    ("zha", "扎炸渣"),
    ("zhai", "摘债窄宅"),
    ("zhan", "展战站占粘"),
    ("zhang", "长张章涨掌障账"),
    ("zhao", "找照招召着赵"),
    ("zhe", "这着者折遮哲"),
    ("zhen", "真针镇振阵珍诊"),
    ("zheng", "正整政证争征症挣"),
    ("zhi", "之只知制直指治职质值支至志置智址纸枝"),
    ("zhong", "中重种众终钟忠"),
    ("zhou", "周州洲轴"),
    ("zhu", "主注助住筑著柱逐煮"),
    ("zhua", "抓"),
    ("zhuan", "专转赚砖"),
    ("zhuang", "装状撞壮"),
    ("zhui", "追坠"),
    ("zhun", "准"),
    ("zhuo", "桌着捉"),
    ("zi", "资自子字紫仔"),
    ("zong", "总宗综纵"),
    ("zou", "走奏"),
    ("zu", "组足族阻租祖"),
    ("zuan", "钻"),
    ("zui", "最罪嘴醉"),
    ("zun", "尊遵"),
    ("zuo", "做作坐座左昨"),
];

static CHAR_TO_PINYIN: Lazy<HashMap<char, &'static str>> = Lazy::new(|| {
    let mut map = HashMap::with_capacity(2048);
    for &(syllable, chars) in PINYIN_GROUPS {
        for ch in chars.chars() {
            map.entry(ch).or_insert(syllable);
        }
    }
    map
});

/// Returns `true` if `c` is a CJK Unified Ideograph.
pub fn is_han(c: char) -> bool {
    matches!(
        c as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF
    )
}

/// Looks up the toneless Mandarin Pinyin syllable for a common Simplified
/// Chinese character.
pub fn char_to_pinyin(c: char) -> Option<&'static str> {
    CHAR_TO_PINYIN.get(&c).copied()
}

/// Normalizes common Mandarin fuzzy-sound pairs (平翘舌 zh/z, ch/c, sh/s;
/// 前后鼻音 in/ing, en/eng, an/ang; n/l).
fn fuzzy_normalize_syllable(s: &str) -> String {
    let body = if let Some(rest) = s.strip_prefix("zh") {
        format!("z{rest}")
    } else if let Some(rest) = s.strip_prefix("ch") {
        format!("c{rest}")
    } else if let Some(rest) = s.strip_prefix("sh") {
        format!("s{rest}")
    } else if let Some(rest) = s.strip_prefix('l') {
        format!("n{rest}")
    } else {
        s.to_string()
    };

    if let Some(stem) = body.strip_suffix("ing") {
        format!("{stem}in")
    } else if let Some(stem) = body.strip_suffix("eng") {
        format!("{stem}en")
    } else if let Some(stem) = body.strip_suffix("ang") {
        format!("{stem}an")
    } else {
        body
    }
}

/// Phonetic distance in `[0.0, 1.0]` between two toneless Mandarin syllables.
fn syllable_distance(a: &str, b: &str) -> f64 {
    if a == b {
        return 0.0;
    }
    if fuzzy_normalize_syllable(a) == fuzzy_normalize_syllable(b) {
        return 0.2;
    }
    if a.len() >= 2 && b.len() >= 2 && levenshtein(a, b) <= 1 {
        return 0.5;
    }
    1.0
}

struct CjkCustomWord<'a> {
    replacement: &'a str,
    chars: Vec<char>,
    syllables: Vec<&'static str>,
}

/// Applies phonetic Pinyin fuzzy matching for CJK custom words of 3+ Han
/// characters directly across continuous Chinese text without requiring spaces.
pub fn apply_cjk_custom_words(text: &str, custom_words: &[String], threshold: f64) -> String {
    if custom_words.is_empty() || text.is_empty() {
        return text.to_string();
    }

    let mut targets: Vec<CjkCustomWord<'_>> = custom_words
        .iter()
        .filter_map(|word| {
            let trimmed = word.trim();
            let chars: Vec<char> = trimmed.chars().collect();
            if chars.len() < MIN_CJK_FUZZY_CHARS || !chars.iter().all(|&c| is_han(c)) {
                return None;
            }
            let syllables: Option<Vec<&'static str>> =
                chars.iter().map(|&c| char_to_pinyin(c)).collect();
            Some(CjkCustomWord {
                replacement: trimmed,
                chars,
                syllables: syllables?,
            })
        })
        .collect();

    if targets.is_empty() {
        return text.to_string();
    }

    // Prefer longer phrases first when multiple custom words overlap.
    targets.sort_by(|a, b| b.chars.len().cmp(&a.chars.len()));

    let max_avg_dist = threshold.clamp(0.0, MAX_CJK_AVG_DISTANCE);
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;

    while i < chars.len() {
        if !is_han(chars[i]) {
            out.push(chars[i]);
            i += 1;
            continue;
        }

        let mut best: Option<(usize, &str, f64)> = None;

        for target in &targets {
            let len = target.chars.len();
            if i + len > chars.len() {
                continue;
            }
            let window = &chars[i..i + len];
            if !window.iter().all(|&c| is_han(c)) {
                continue;
            }
            // Exact match already present — leave intact and don't let a shorter
            // fuzzy target override an exact custom word.
            if window == target.chars.as_slice() {
                best = Some((len, target.replacement, -1.0));
                break;
            }

            let mut total_dist = 0.0;
            let mut close_matches = 0usize;
            let mut all_known = true;
            for (ch, &target_syl) in window.iter().zip(target.syllables.iter()) {
                let Some(syl) = char_to_pinyin(*ch) else {
                    all_known = false;
                    break;
                };
                let d = syllable_distance(syl, target_syl);
                if d >= 1.0 {
                    all_known = false;
                    break;
                }
                if d <= 0.25 {
                    close_matches += 1;
                }
                total_dist += d;
            }

            if !all_known || close_matches < len - 1 {
                continue;
            }

            let avg_dist = total_dist / (len as f64);
            if avg_dist <= max_avg_dist {
                let is_better = best.as_ref().is_none_or(|(best_len, _, best_score)| {
                    avg_dist < *best_score || (avg_dist == *best_score && len > *best_len)
                });
                if is_better {
                    best = Some((len, target.replacement, avg_dist));
                }
            }
        }

        if let Some((len, replacement, _)) = best {
            out.push_str(replacement);
            i += len;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn replaces_exact_homophone_three_plus_char_cjk_terms() {
        let custom = vec![
            "小马语音".to_string(),
            "微信输入法".to_string(),
            "通义千问".to_string(),
        ];
        assert_eq!(
            apply_cjk_custom_words(
                "我觉得小马宇音比微心输入法更好用，接入了通意千问。",
                &custom,
                0.3
            ),
            "我觉得小马语音比微信输入法更好用，接入了通义千问。"
        );
    }

    #[test]
    fn replaces_fuzzy_mandarin_pronunciation_pairs() {
        let custom = vec!["向量数据库".to_string(), "知识库".to_string()];
        assert_eq!(
            apply_cjk_custom_words("把文档写进向量数剧库和资识苦里。", &custom, 0.3),
            "把文档写进向量数据库和知识库里。"
        );
    }

    #[test]
    fn skips_short_two_char_cjk_terms_to_prevent_false_replacements() {
        let custom = vec!["你号".to_string(), "公式".to_string()];
        assert_eq!(
            apply_cjk_custom_words("你好，欢迎来到公司。", &custom, 1.0),
            "你好，欢迎来到公司。"
        );
    }

    #[test]
    fn preserves_unrelated_phrases_even_at_high_threshold() {
        let custom = vec!["微信输入法".to_string(), "小红书".to_string()];
        let input = "今天下午三点开会讨论架构方案，顺便看了小红猫和小红花。";
        assert_eq!(apply_cjk_custom_words(input, &custom, 1.0), input);
    }
}
