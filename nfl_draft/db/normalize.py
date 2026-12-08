"""Name, school and position normalization shared by the MongoDB loader.

School maps are the same ones used in nfl_draft/cleaning (copied, because the
cleaning modules execute their whole pipeline on import).
"""
import re

import pandas as pd

PFF_SCHOOL_MAP = {
    "OHIO STATE": "Ohio State", "FLORIDA ST": "Florida State", "PENN STATE": "Penn State",
    "NOTRE DAME": "Notre Dame", "MICHIGAN": "Michigan", "GEORGIA": "Georgia",
    "ALABAMA": "Alabama", "OREGON ST": "Oregon State", "OREGON": "Oregon",
    "WASHINGTON": "Washington", "DUKE": "Duke", "NORTH CAROLINA": "North Carolina",
    "N CAROLINA": "North Carolina", "NC STATE": "North Carolina State",
    "VIRGINIA TECH": "Virginia Tech", "VA TECH": "Virginia Tech",
    "UCLA": "UCLA", "USC": "USC", "CAL": "California", "STANFORD": "Stanford",
    "OKLAHOMA": "Oklahoma", "TEXAS": "Texas", "LSU": "LSU", "AUBURN": "Auburn",
    "TENNESSEE": "Tennessee", "BYU": "BYU", "HOUSTON": "Houston", "YALE": "Yale",
    "ARIZONA": "Arizona", "ARIZONA ST": "Arizona State", "KENTUCKY": "Kentucky",
    "CONNECTICUT": "Connecticut", "UCONN": "Connecticut",
    "E KENTUCKY": "Eastern Kentucky", "GA STATE": "Georgia State",
    "GA TECH": "Georgia Tech", "WASH STATE": "Washington State",
    "S CAROLINA": "South Carolina", "COLO STATE": "Colorado State",
    "MICH STATE": "Michigan State", "MISS STATE": "Mississippi State",
    "OLE MISS": "Mississippi", "BOISE ST": "Boise State",
    "BOSTON COL": "Boston College", "KANSAS ST": "Kansas State",
    "S DIEGO ST": "San Diego State", "W MICHIGAN": "Western Michigan",
    "W VIRGINIA": "West Virginia", "TEXAS A&M": "Texas A&M",
    "NWESTERN": "Northwestern", "MIAMI FL": "Miami", "MIAMI OH": "Miami (OH)",
    "W KENTUCKY": "Western Kentucky", "UTEP": "Texas-El Paso",
    "UTSA": "Texas-San Antonio", "APP STATE": "Appalachian State",
    "C MICHIGAN": "Central Michigan", "E MICHIGAN": "Eastern Michigan",
    "DOMINION": "Old Dominion", "TCU": "TCU", "UNLV": "UNLV", "FLORIDA": "Florida",
    "ARKANSAS": "Arkansas", "VANDERBILT": "Vanderbilt", "IOWA": "Iowa",
    "ILLINOIS": "Illinois", "INDIANA": "Indiana", "KANSAS": "Kansas",
    "MARYLAND": "Maryland", "MINNESOTA": "Minnesota", "MISSOURI": "Missouri",
    "NEBRASKA": "Nebraska", "RUTGERS": "Rutgers", "TEXAS TECH": "Texas Tech",
    "PURDUE": "Purdue", "WAKE FOREST": "Wake Forest", "CLEMSON": "Clemson",
    "PITTSBURGH": "Pittsburgh", "SMU": "SMU", "COLORADO": "Colorado",
    "OKLAHOMA ST": "Oklahoma State", "IOWA ST": "Iowa State",
    "BAYLOR": "Baylor", "CINCINNATI": "Cincinnati", "UCF": "UCF",
    "MEMPHIS": "Memphis", "TULANE": "Tulane", "TULSA": "Tulsa",
    "N ILLINOIS": "Northern Illinois", "NAVY": "Navy", "ARMY": "Army",
    "AIR FORCE": "Air Force", "UTAH": "Utah", "COLORADO ST": "Colorado State",
    "UTAH ST": "Utah State", "WYOMING": "Wyoming", "NEW MEXICO": "New Mexico",
    "HAWAII": "Hawaii", "FRESNO ST": "Fresno State",
    "SAN JOSE ST": "San Jose State", "NEVADA": "Nevada",
    "FIU": "Florida International", "FLORIDA INTL": "Florida International",
    "GA SOUTHRN": "Georgia Southern", "GEORGIA SOUTHERN": "Georgia Southern",
    "ARK STATE": "Arkansas State", "LIBERTY": "Liberty",
    "JAMES MADISON": "James Madison", "S JOSE ST": "San Jose State",
}

COMBINE_SCHOOL_UPPER = {
    "NOTRE DAME": "Notre Dame", "ALABAMA": "Alabama", "PENN STATE": "Penn State",
    "WASHINGTON": "Washington", "GEORGIA": "Georgia", "HOUSTON": "Houston",
    "OKLAHOMA": "Oklahoma", "MARYLAND": "Maryland", "KANSAS": "Kansas",
    "TCU": "TCU", "MISSOURI": "Missouri", "TEXAS": "Texas",
    "UTAH": "Utah", "PITTSBURGH": "Pittsburgh", "GA STATE": "Georgia State",
    "MICHIGAN": "Michigan", "CONNECTICUT": "Connecticut", "UCONN": "Connecticut",
    "UCF": "UCF", "OHIO STATE": "Ohio State", "FLORIDA STATE": "Florida State",
    "OHIO ST.": "Ohio State", "VIRGINIA TECH": "Virginia Tech",
    "S CAROLINA": "South Carolina", "COLO STATE": "Colorado State",
    "MICH STATE": "Michigan State", "MISS STATE": "Mississippi State",
    "OLE MISS": "Mississippi", "BOISE ST": "Boise State",
    "ARIZONA ST": "Arizona State", "NC STATE": "North Carolina State",
    "N CAROLINA": "North Carolina", "NORTH CAROLINA": "North Carolina",
    "TEXAS A&M": "Texas A&M", "NORTHWESTERN": "Northwestern",
    "ILLINOIS": "Illinois", "WAKE FOREST": "Wake Forest",
    "TEXAS TECH": "Texas Tech", "SAN DIEGO ST": "San Diego State",
    "SMU": "SMU", "CLEMSON": "Clemson", "ARKANSAS": "Arkansas",
    "VANDERBILT": "Vanderbilt", "LSU": "LSU", "IOWA": "Iowa",
    "INDIANA": "Indiana", "TENNESSEE": "Tennessee", "FLORIDA": "Florida",
    "MINNESOTA": "Minnesota", "NEBRASKA": "Nebraska",
    "BAYLOR": "Baylor", "COLORADO": "Colorado", "CINCINNATI": "Cincinnati",
    "MEMPHIS": "Memphis", "TULANE": "Tulane", "UTAH STATE": "Utah State",
    "LIBERTY": "Liberty",
}

COMBINE_SCHOOL_ALIAS = {
    "Ole Miss": "Mississippi", "Miami (FL)": "Miami", "Southern California": "USC",
    "Ohio St.": "Ohio State", "Florida St.": "Florida State",
    "Penn St.": "Penn State", "North Carolina St.": "North Carolina State",
    "NC State": "North Carolina State", "Oregon St.": "Oregon State",
    "Washington St.": "Washington State", "Cal": "California",
    "Brigham Young": "BYU", "Central Florida": "UCF", "LA-Lafayette": "Louisiana",
    "West. Michigan": "Western Michigan", "Mississippi St.": "Mississippi State",
    "Arizona St.": "Arizona State", "Boise St.": "Boise State",
    "North Dakota St.": "North Dakota State", "Boston Col.": "Boston College",
    "San Diego St.": "San Diego State", "Lousiville": "Louisville",
    "Syracruse": "Syracuse", "Georgia Tech": "Georgia Tech",
    "Louisiana State": "LSU",
}

POS_GROUPS = ["QB", "RB", "WR", "TE", "OT", "IOL", "EDGE", "DT", "LB", "CB", "S", "ST"]

_POS_MAP = {
    "QB": "QB", "RB": "RB", "HB": "RB", "FB": "RB",
    "WR": "WR", "TE": "TE",
    "OT": "OT", "T": "OT", "LT": "OT", "RT": "OT",
    "OG": "IOL", "G": "IOL", "C": "IOL", "OC": "IOL", "OL": "IOL", "IOL": "IOL", "LG": "IOL", "RG": "IOL",
    "DE": "EDGE", "EDGE": "EDGE", "ED": "EDGE",
    "DT": "DT", "DL": "DT", "DI": "DT", "NT": "DT", "IDL": "DT",
    "LB": "LB", "ILB": "LB", "OLB": "LB", "MLB": "LB",
    "CB": "CB", "DB": "CB",
    "S": "S", "FS": "S", "SS": "S", "SAF": "S",
    "K": "ST", "P": "ST", "LS": "ST",
}


def pos_group(pos):
    """Map a raw position label to one of POS_GROUPS (None if unknown)."""
    if pos is None or (isinstance(pos, float) and pd.isna(pos)):
        return None
    return _POS_MAP.get(str(pos).strip().upper())


def normalize_name(name):
    """Upper-case, strip suffixes and punctuation: "Marvin Harrison Jr." -> "MARVIN HARRISON"."""
    s = str(name).strip().upper()
    s = re.sub(r"\s+(III|II|IV|V|JR|SR|JR\.|SR\.)$", "", s)
    s = re.sub(r"[.\',\-]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")


def normalize_pff_school(name):
    if name is None or pd.isna(name):
        return None
    name = str(name).strip().upper()
    return PFF_SCHOOL_MAP.get(name, name.title())


def normalize_school(name):
    """Normalize a combine / draft-board school name to the same vocabulary as normalize_pff_school."""
    if name is None or pd.isna(name):
        return None
    x = str(name).strip()
    if x.upper() in COMBINE_SCHOOL_UPPER:
        return COMBINE_SCHOOL_UPPER[x.upper()]
    return COMBINE_SCHOOL_ALIAS.get(x, x)
