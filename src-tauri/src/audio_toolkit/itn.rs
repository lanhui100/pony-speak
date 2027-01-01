//! Deterministic, pure-Rust (<5ms) Chinese Inverse Text Normalization (ITN)
//! and CJK–Latin typography spacing.
//!
//! Converts unambiguous spoken Mandarin numeric expressions (percentages, clock
//! times, and numbers attached to measurement/technical units) into written
//! Arabic digits and inserts clean single-space boundaries between Han
//! characters and adjacent ASCII alphanumerics. Non-CJK text is returned
//! untouched in O(N).

use once_cell::sync::Lazy;
use regex::{Captures, Regex};

use super::pinyin::is_han;

/// Spoken percentage: e.g. `百分之三十五` -> `35%`, `百分之九十九点五` -> `99.5%`.
static RE_PERCENT: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"百分之([零〇一二两三四五六七八九十百千万点]+)").unwrap());

/// Spoken clock time with explicit minute/half/o'clock marker:
/// e.g. `三点半` -> `3:30`, `下午三点十五分` -> `下午3:15`, `九点零五分` -> `9:05`,
/// `十点整` -> `10:00`. Deliberately requires `半`/`整`/`分` or explicit minute
/// digits so idiomatic `一点儿` / `有一点` / `快一点` are never rewritten.
static RE_TIME: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"([零〇一二两三四五六七八九十]{1,3})点(半|整|([零〇一二三四五六七八九十]{1,3})分)")
        .unwrap()
});

/// Spoken number directly preceding a technical or measurement unit.
/// Excludes ambiguous generic counters (`个`, `下`, `次`, `点`) to avoid
/// corrupting Chinese idioms like `一个`, `一下`, `一定`, `一般`, `十分`.
static RE_UNIT_NUM: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"([零〇一二两三四五六七八九十百千万点]+)(毫秒|分钟|小时|美元|公里|厘米|毫米|千克|公斤|个月|GB|MB|KB|TB|ms|px|秒|天|周|年|元|块|米|克|斤|度|兆)",
    )
    .unwrap()
});

/// Parse a Chinese cardinal number (`0..=999_999_999`) or decimal (`三点五`).
pub fn parse_chinese_number(raw: &str) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    if let Some((int_part, frac_part)) = raw.split_once('点') {
        if int_part.is_empty() || frac_part.is_empty() || frac_part.contains('点') {
            return None;
        }
        let int_val = parse_chinese_integer(int_part)?;
        let mut frac_digits = String::with_capacity(frac_part.chars().count());
        for ch in frac_part.chars() {
            let d = char_digit(ch)?;
            frac_digits.push(char::from(b'0' + d as u8));
        }
        return Some(format!("{int_val}.{frac_digits}"));
    }
    parse_chinese_integer(raw).map(|v| v.to_string())
}

fn char_digit(c: char) -> Option<u64> {
    match c {
        '零' | '〇' => Some(0),
        '一' => Some(1),
        '二' | '两' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

fn parse_chinese_integer(raw: &str) -> Option<u64> {
    if raw.is_empty() {
        return None;
    }
    let chars: Vec<char> = raw.chars().collect();

    // Pure digit sequence (e.g. "二零二六" or "零五") without unit multipliers.
    if chars.iter().all(|&c| char_digit(c).is_some()) {
        if chars.len() == 1 {
            return char_digit(chars[0]);
        }
        let mut val: u64 = 0;
        for c in chars {
            val = val.checked_mul(10)?.checked_add(char_digit(c)?)?;
        }
        return Some(val);
    }

    let mut total: u64 = 0;
    let mut section: u64 = 0;
    let mut current: Option<u64> = None;

    for ch in chars {
        if let Some(d) = char_digit(ch) {
            // Reject consecutive non-zero digits inside a multiplier expression
            // (e.g. approximate Mandarin numbers like "两三百" or "七八十"),
            // while still allowing internal zero placeholders ("二百零五").
            if matches!(current, Some(prev) if prev != 0) {
                return None;
            }
            current = Some(d);
            continue;
        }
        match ch {
            '十' => {
                let mult = current.take().unwrap_or(1);
                section = section.checked_add(mult.checked_mul(10)?)?;
            }
            '百' => {
                let mult = current.take()?;
                section = section.checked_add(mult.checked_mul(100)?)?;
            }
            '千' => {
                let mult = current.take()?;
                section = section.checked_add(mult.checked_mul(1000)?)?;
            }
            '万' => {
                let part = section.checked_add(current.take().unwrap_or(0))?;
                if part == 0 {
                    return None;
                }
                total = total.checked_add(part.checked_mul(10_000)?)?;
                section = 0;
            }
            _ => return None,
        }
    }

    if let Some(d) = current {
        section = section.checked_add(d)?;
    }
    total.checked_add(section)
}

/// Inserts a single ASCII space at Han <-> ASCII alphanumeric boundaries
/// (e.g. `"使用Qwen3模型"` -> `"使用 Qwen3 模型"`), preserving tight numeric
/// units like `"350ms"` or `"128GB"`.
pub fn apply_cjk_latin_spacing(text: &str) -> String {
    if !text.chars().any(is_han) {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    for (idx, &ch) in chars.iter().enumerate() {
        if idx > 0 {
            let prev = chars[idx - 1];
            let han_to_ascii = is_han(prev) && ch.is_ascii_alphanumeric();
            let ascii_to_han = prev.is_ascii_alphanumeric() && is_han(ch);
            if han_to_ascii || ascii_to_han {
                out.push(' ');
            }
        }
        out.push(ch);
    }
    out
}

/// Returns `true` if `c` is Japanese Hiragana or Katakana.
fn is_kana(c: char) -> bool {
    matches!(c as u32, 0x3040..=0x30FF)
}

/// Applies deterministic Chinese ITN (percentages, clock times, and unit
/// quantities) followed by CJK–Latin boundary spacing. Returns non-CJK and
/// Japanese (Kana-containing) text verbatim.
pub fn format_chinese_itn_and_spacing(text: &str) -> String {
    if !text.chars().any(is_han) || text.chars().any(is_kana) {
        return text.to_string();
    }

    // 1. Percentages: 百分之三十五点五 -> 35.5%
    let step1 = RE_PERCENT.replace_all(text, |caps: &Captures| {
        parse_chinese_number(&caps[1])
            .map(|n| format!("{n}%"))
            .unwrap_or_else(|| caps[0].to_string())
    });

    // 2. Clock times: 三点半 -> 3:30, 下午三点十五分 -> 下午3:15, 九点零五分 -> 9:05
    let step2 = RE_TIME.replace_all(&step1, |caps: &Captures| {
        let Some(hour) = parse_chinese_integer(&caps[1]) else {
            return caps[0].to_string();
        };
        if hour > 24 {
            return caps[0].to_string();
        }
        let (minute_val, minute_str) = match &caps[2] {
            "半" => (30u64, "30".to_string()),
            "整" => (0u64, "00".to_string()),
            _ => {
                let Some(min_raw) = caps.get(3).map(|m| m.as_str()) else {
                    return caps[0].to_string();
                };
                let Some(min) = parse_chinese_integer(min_raw) else {
                    return caps[0].to_string();
                };
                if min >= 60 {
                    return caps[0].to_string();
                }
                (min, format!("{min:02}"))
            }
        };
        if hour == 24 && minute_val > 0 {
            return caps[0].to_string();
        }
        format!("{hour}:{minute_str}")
    });

    // 3. Quantities with explicit measurement/tech units
    let step3 = RE_UNIT_NUM.replace_all(&step2, |caps: &Captures| {
        let raw_num = &caps[1];
        let unit = &caps[2];
        // Guard single-char idiomatic combos like "一天", "一年", "一度", "一块去",
        // "一元二次" when the spoken number is just "一" + generic noun.
        if raw_num == "一" && matches!(unit, "天" | "年" | "周" | "度" | "块" | "元") {
            return caps[0].to_string();
        }
        // Guard bare multi-digit Mandarin approximate numbers (e.g. "两三天",
        // "一两个月", "三四个小时") so they are never fused into "23天"/"12个月".
        // Allow 4-digit spoken years like "二零二六年" -> "2026 年".
        let has_unit_or_dot = raw_num
            .chars()
            .any(|c| matches!(c, '十' | '百' | '千' | '万' | '点'));
        if !has_unit_or_dot && raw_num.chars().count() >= 2 {
            let is_four_digit_year = unit == "年" && raw_num.chars().count() == 4;
            if !is_four_digit_year {
                return caps[0].to_string();
            }
        }
        parse_chinese_number(raw_num)
            .map(|n| format!("{n}{unit}"))
            .unwrap_or_else(|| caps[0].to_string())
    });

    // 4. Clean CJK–Latin spacing
    apply_cjk_latin_spacing(&step3)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn converts_chinese_percentages_times_and_units() {
        assert_eq!(
            format_chinese_itn_and_spacing("准确率提升了百分之九十五点五。"),
            "准确率提升了 95.5%。"
        );
        assert_eq!(
            format_chinese_itn_and_spacing("下午三点半开会，九点零五分结束，十点整发版。"),
            "下午 3:30 开会，9:05 结束，10:00 发版。"
        );
        assert_eq!(
            format_chinese_itn_and_spacing("延迟降到了三百五十毫秒，显存占用两千五百兆。"),
            "延迟降到了 350 毫秒，显存占用 2500 兆。"
        );
    }

    #[test]
    fn adds_clean_cjk_latin_spacing_without_breaking_units() {
        assert_eq!(
            format_chinese_itn_and_spacing("使用Qwen3模型测试API延迟350ms。"),
            "使用 Qwen3 模型测试 API 延迟 350ms。"
        );
    }

    #[test]
    fn preserves_chinese_idioms_and_non_cjk_text() {
        let idiom = "这件事有一点复杂，我们一块去看看万年历和一元二次方程，二十四点三十分不合法。";
        assert_eq!(format_chinese_itn_and_spacing(idiom), idiom);

        // Approximate spoken numbers must never be fused into multi-digit integers.
        assert_eq!(format_chinese_itn_and_spacing("等两三天"), "等两三天");
        assert_eq!(format_chinese_itn_and_spacing("一两个月"), "一两个月");
        assert_eq!(format_chinese_itn_and_spacing("三四个小时"), "三四个小时");
        assert_eq!(format_chinese_itn_and_spacing("两三百毫秒"), "两三百毫秒");
        assert_eq!(format_chinese_itn_and_spacing("二百零五毫秒"), "205 毫秒");
        assert_eq!(format_chinese_itn_and_spacing("二零二六年"), "2026 年");

        let japanese = "日本語のAPIテストは十秒で完了しました。";
        assert_eq!(format_chinese_itn_and_spacing(japanese), japanese);

        let english = "Hello world, latency is 350ms on Qwen3-ASR-0.6B.";
        assert_eq!(format_chinese_itn_and_spacing(english), english);
    }
}
