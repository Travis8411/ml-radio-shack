# US FCC Part 97 (47 CFR 97.305 / 97.307(f)) band & submode restriction engine.
# Defaults assume US amateur privileges; operators outside Region 2 / US can adjust band limits in Settings.

HF_BANDS = {"160m", "80m", "60m", "40m", "30m", "20m", "17m", "15m", "12m"}
VHF_UHF_BANDS = {"6m", "2m", "70cm"}
ALL_BANDS = HF_BANDS | {"10m"} | VHF_UHF_BANDS
HF_AND_10M = HF_BANDS | {"10m"}
FM_ALLOWED_BANDS = {"10m", "6m", "2m", "70cm"}


def is_variant_allowed(band: str, family: str, variant: str = "") -> tuple[bool, str]:
    """Return (allowed, reason) for operating (family, variant) on band."""
    b = (band or "").strip()
    fam = (family or "").strip().lower()
    v = (variant or "").strip().upper()

    if b == "OOB" or (b and b not in ALL_BANDS):
        return False, f"Frequency is outside standard amateur bands ({b or 'OOB'}) — TX blocked."

    # 1. Packet / APRS (unified UI category or backend family)
    if fam in ("packet", "vhf1200", "hf300", "pkt9600"):
        if "9600" in v or fam == "pkt9600":
            if b not in VHF_UHF_BANDS:
                return False, f"9600-baud G3RUH/IL2P is restricted to 6m/2m/70cm (not allowed on {b})."
            return True, ""
        if "1200" in v or fam == "vhf1200":
            if b not in FM_ALLOWED_BANDS:
                return False, f"1200-baud Bell-202 FM packet is restricted to 10m (29.0–29.7 MHz) & VHF/UHF (not allowed on {b})."
            return True, ""
        if "300" in v or fam == "hf300":
            if b not in HF_AND_10M:
                return False, f"HF 300-baud AFSK packet is for HF bands (160m–10m); use 1200/9600 on {b}."
            return True, ""
        return True, ""

    # 2. Winlink (VARA HF / ARDOP vs VARA FM / Packet Winlink 1200)
    if fam == "winlink":
        if "VARA FM" in v or "PACKET" in v or "1200" in v:
            if b not in FM_ALLOWED_BANDS:
                return False, f"{variant} requires FM channels (10m FM / 6m / 2m / 70cm) — not allowed on {b}."
            return True, ""
        if b in VHF_UHF_BANDS and ("VARA HF" in v or "ARDOP" in v):
            return False, f"{variant} is an HF modem; select VARA FM or Packet Winlink on {b}."
        return True, ""

    # 3. Voice (SSB / FM / AM)
    if fam == "ssb_voice":
        if b == "30m":
            return False, "Voice/phone modes are prohibited on 30m (CW/RTTY/Data only, 200 W max)."
        if "FM" in v and b not in FM_ALLOWED_BANDS:
            return False, f"FM Voice is not permitted on {b} (allowed on 10m 29.0–29.7 MHz, 6m, 2m, 70cm)."
        if b == "60m":
            if "AM" in v:
                return False, "AM Voice is not permitted on 60m (USB/CW/Data <= 2.8 kHz only)."
            if "LSB" in v:
                return False, "60m requires USB (LSB is not permitted on 60m)."
            if "ESSB" in v or "3.4" in v:
                return False, "ESSB (3.4 kHz) exceeds the 2.8 kHz bandwidth limit on 60m."
        return True, ""

    # 3B. VHF/UHF Digital Voice (DMR / P25 / M17 — 9 to 12.5 kHz wideband 4-FSK)
    if fam in ("dmr", "p25", "m17"):
        if b not in VHF_UHF_BANDS:
            return False, f"{fam.upper()} (9–12.5 kHz 4-FSK) is restricted to VHF/UHF (6m/2m/70cm), not {b}."
        return True, ""

    # 4. FreeDV (Digital Voice)
    if fam == "freedv":
        if b == "30m":
            return False, "Voice modes (including FreeDV) are prohibited on 30m."
        if ("2400A" in v or "2400B" in v) and b not in VHF_UHF_BANDS:
            return False, f"{variant} (5 kHz VHF/UHF 4-FSK) is restricted to 6m/2m/70cm (not allowed on {b})."
        return True, ""

    # 5. SSTV (Image)
    if fam == "sstv":
        if b in ("30m", "60m"):
            return False, f"SSTV image modes are not permitted on {b} under US Part 97."
        return True, ""

    # 6. WEFAX (RX-only marine broadcasts; never TX on ham bands)
    if fam == "wefax":
        return True, "WEFAX is receive-only (NOAA/NWS marine broadcasts)."

    # 7. JT65
    if fam == "jt65":
        if "JT65C" in v and b not in {"2m", "70cm"}:
            return False, f"JT65C (710 Hz spacing) is used on 2m/70cm EME (not allowed on {b})."
        if "JT65B" in v and b not in VHF_UHF_BANDS:
            return False, f"JT65B (VHF/UHF spacing) is restricted to 6m/2m/70cm (not allowed on {b})."
        if "JT65A" in v and b not in (HF_AND_10M | {"6m"}):
            return False, f"JT65A is for HF/10m/6m; use JT65B or JT65C on {b}."
        return True, ""

    # 8. Q65
    if fam == "q65":
        wide = any(v.startswith(f"Q65-{c}{s}") for c in ("15", "30", "60", "120", "300") for s in ("C", "D", "E"))
        if wide and b not in VHF_UHF_BANDS:
            return False, f"Wide Q65 submode ({variant}) is restricted to VHF/UHF (6m/2m/70cm)."
        return True, ""

    # 9. MSK144 (Meteor scatter)
    if fam == "msk144":
        if b not in FM_ALLOWED_BANDS:
            return False, f"MSK144 (2 kHz meteor scatter) is restricted to 10m/6m/2m/70cm (not standard/allowed on {b})."
        return True, ""

    # 10. All remaining narrow-band digital/CW modes (<= 2.8 kHz) are valid across 160m-70cm
    return True, ""


def filter_allowed_variants(band: str, family: str, variants: list[str]) -> list[str]:
    """Return only variants allowed on band (empty list if whole family is disallowed)."""
    return [v for v in variants if is_variant_allowed(band, family, v)[0]]


def suggest_band_for_variant(family: str, variant: str = "") -> str:
    fam = (family or "").lower()
    v = (variant or "").upper()
    if "9600" in v or fam == "pkt9600" or "2400A" in v or "2400B" in v or "JT65C" in v:
        return "70cm" if "JT65C" in v or "9600" in v else "2m"
    if "1200" in v or "VARA FM" in v or fam == "vhf1200" or ("FM" in v and fam == "ssb_voice") or "JT65B" in v:
        return "2m"
    if fam in ("dmr", "m17"):
        return "70cm"
    if fam == "p25":
        return "2m"
    if fam == "msk144" or fam == "q65":
        return "6m"
    if "300" in v or fam == "hf300":
        return "30m"
    return "20m"
