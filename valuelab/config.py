"""Central configuration. Change rules HERE, not inside pages (rules are frozen before viewing returns)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"

# Companies used in the 60-second pitch / short app: permanently excluded from every screen.
PITCH_EXCLUSIONS = {"PLUG", "LOW"}

# Course rules (Class 9, ch.10): formation 1 July, statements need FYE + 6 months < formation.
FORMATION_MONTH = 7
ACCOUNTING_LAG_MONTHS = 6
FIRST_FORMATION_YEAR = 2012      # small-company XBRL starts with FY2011 10-Ks (filed 2012); 2011 had only ~690 firms
SIZE_CUT_BOTTOM_PCT = 0.40       # Class 6 slide 6: cut the bottom 40% by market cap

# Default analytical choices (flagged [PROPOSAL] in the plan: confirm against the textbook)
NORMALIZATION_YEARS = 5
NORMALIZATION_MIN_YEARS = 3
MIN_INDUSTRY_PEERS = 10
WINSOR = (0.01, 0.99)

# SEC XBRL (us-gaap) tags. Lower index = higher priority. Annual (10-K) facts only.
# Duration fields must cover ~1 year; instant fields are balance-sheet dates.
DURATION_TAGS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax",
                "RevenueFromContractWithCustomerIncludingAssessedTax", "SalesRevenueNet",
                "SalesRevenueGoodsNet", "SalesRevenueServicesNet"],
    "cogs": ["CostOfGoodsAndServicesSold", "CostOfRevenue", "CostOfGoodsSold",
             "CostOfServices", "CostOfGoodsAndServiceExcludingDepreciationDepletionAndAmortization"],
    "gross_profit": ["GrossProfit"],
    "ebit": ["OperatingIncomeLoss"],
    # Fallback inputs used ONLY when OperatingIncomeLoss is not tagged (see ratios.operating_income)
    "pretax_income": ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                      "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"],
    "interest_expense": ["InterestExpense", "InterestExpenseDebt"],
    "costs_and_expenses": ["CostsAndExpenses"],
    "net_income": ["NetIncomeLoss", "ProfitLoss", "NetIncomeLossAvailableToCommonStockholdersBasic"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities",
            "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets",
              "PaymentsForCapitalImprovements"],
    "buyback_cash": ["PaymentsForRepurchaseOfCommonStock"],
    "issuance_cash": ["ProceedsFromIssuanceOfCommonStock",
                      "ProceedsFromStockOptionsExercised"],
}
INSTANT_TAGS = {
    "assets": ["Assets"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue",
             "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"],
    "debt_lt": ["LongTermDebtNoncurrent", "LongTermNotesPayable", "ConvertibleNotesPayableNoncurrent",
                "SeniorNotesNoncurrent"],
    "debt_cur": ["DebtCurrent", "LongTermDebtCurrent", "ShortTermBorrowings"],
    "lease_lt": ["OperatingLeaseLiabilityNoncurrent"],
    "lease_cur": ["OperatingLeaseLiabilityCurrent"],
}
# Weighted-average share counts (annual, whole-company totals, so they include ALL share classes).
# Used when the cover-page / balance-sheet count is missing (multi-class firms such as Meta report those by class
# with an XBRL dimension, which the SEC "companyfacts" feed leaves out).
SHARE_DURATION_TAGS = {"wavg_basic": ["WeightedAverageNumberOfSharesOutstandingBasic"],
                       "wavg_diluted": ["WeightedAverageNumberOfDilutedSharesOutstanding"]}
# Companies whose SEC identifier changed (holding-company reorganisations). ticker -> earlier CIKs whose filings
# are the same business history. Exxon Mobil: old CIK 34088, now filed under ExxonMobil Holdings Corp.
CIK_PREDECESSORS = {"XOM": [34088], "GOOGL": [1288776], "DIS": [1001039], "AVGO": [1441634],
                    "MDT": [64670], "WBA": [104207], "LIN": [884905], "ETN": [31277]}
# (Exxon, Alphabet, Disney, Broadcom/Avago, Medtronic, Walgreens, Linde/Praxair, Eaton: new holding companies with new SEC IDs)
ALIAS_NAME_EXEMPT = {"GOOGL", "AVGO", "LIN"}   # old legal name shares no word with the new one (Google/Alphabet, Avago/Broadcom, Praxair/Linde)
# A market cap more than this many times larger than BOTH total assets and revenue is treated as a data error.
MAX_MKTCAP_TO_SIZE = 300
# Stricter limit when the share count comes only from weighted averages (their unit scale is sometimes 1000x wrong).
WAVG_MKTCAP_TO_SIZE = 30
# A market cap more than this many times above BOTH neighbouring years' market caps (which agree with each other) is a spike.
MKTCAP_SPIKE_FACTOR = 20
# Share counts are in unit "shares"
SHARE_INSTANT_TAGS = {"shares_bs": ["CommonStockSharesOutstanding"]}
ANNUAL_DAYS = (340, 380)

EXCLUDED_SECTOR_SIC_RANGES = [(6000, 6799)]  # Finance, insurance, real estate (default exclusion)
