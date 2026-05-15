"""Hand-labelled ground truth for the sample CSV transactions.

Each tuple is ``(description, expected_category, expected_subcategory)``.
The descriptions are drawn from :file:`data/sample/*.csv` so the accuracy
test (see :mod:`tests.test_categorize.test_accuracy`) actually exercises
the same inputs the user will hit on day one.

Labels were chosen by reading each line in the sample exports and pinning
it to the most appropriate cell in the taxonomy. Ambiguous cases (Target
groceries vs Target shopping, Walmart same) are deliberately mapped to the
most common interpretation for typical US household spending.
"""

from __future__ import annotations

GROUND_TRUTH: tuple[tuple[str, str, str], ...] = (
    # Recurring subscriptions
    ("NETFLIX.COM 866-579-7172 CA", "Subscriptions & Recurring", "Streaming"),
    ("SPOTIFY USA 877-778-9176", "Subscriptions & Recurring", "Streaming"),
    ("DISNEY PLUS 888-905-7888", "Subscriptions & Recurring", "Streaming"),
    ("HULU 877-485-8587 CA", "Subscriptions & Recurring", "Streaming"),
    ("APL*ITUNES.COM/BILL 866-712-7753 CA", "Subscriptions & Recurring", "Streaming"),
    ("APPLE.COM/BILL ICLOUD STORAGE", "Subscriptions & Recurring", "Cloud Storage"),
    ("GOOGLE STORAGE GOOGLE.COM", "Subscriptions & Recurring", "Cloud Storage"),
    ("CRUNCH FITNESS MEMBERSHIP", "Subscriptions & Recurring", "Memberships"),
    ("PLANET FITNESS MEMBERSHIP", "Subscriptions & Recurring", "Memberships"),
    ("24 HOUR FITNESS", "Subscriptions & Recurring", "Memberships"),
    # Utilities / housing
    ("GREYSTONE PROPERTY MGMT RENT 04/2026", "Housing", "Rent/Mortgage"),
    ("SUNSET REALTY RENT MAR", "Housing", "Rent/Mortgage"),
    ("VERIZON WIRELESS RECURRING PMT", "Housing", "Utilities"),
    ("VERIZON FIOS INTERNET BILLPAY", "Housing", "Utilities"),
    ("COMCAST CABLE BILLPAY", "Housing", "Utilities"),
    ("AT&T WIRELESS RECURRING BILL PAY", "Housing", "Utilities"),
    # Groceries
    ("WHOLEFDS MKT #10312 AUSTIN TX", "Food", "Groceries"),
    ("TRADER JOE'S #225 AUSTIN TX", "Food", "Groceries"),
    ("HARRIS TEETER #234 AUSTIN TX", "Food", "Groceries"),
    ("H-E-B #024 HOUSTON TX", "Food", "Groceries"),
    ("KROGER #4231 HOUSTON TX", "Food", "Groceries"),
    ("CUB FOODS #234 MINNEAPOLIS MN", "Food", "Groceries"),
    ("SAFEWAY #1234", "Food", "Groceries"),
    ("COSTCO WHSE #1142 ROUND ROCK TX", "Food", "Groceries"),
    ("WALMART SUPERCENTER #1342 AUSTIN TX", "Food", "Groceries"),
    # Dining out / coffee / delivery
    ("CHIPOTLE 0432 AUSTIN TX", "Food", "Dining Out"),
    ("CHIPOTLE 0892 MINNEAPOLIS MN", "Food", "Dining Out"),
    ("PANERA BREAD #984 AUSTIN TX", "Food", "Dining Out"),
    ("PANDA EXPRESS #2305 AUSTIN TX", "Food", "Dining Out"),
    ("PEI WEI #345 HOUSTON TX", "Food", "Dining Out"),
    ("STARBUCKS STORE 24091 AUSTIN TX", "Food", "Coffee Shops"),
    ("PEET'S COFFEE #1042 MINNEAPOLIS MN", "Food", "Coffee Shops"),
    ("DUNKIN #345820 AUSTIN TX", "Food", "Coffee Shops"),
    ("DOORDASH*PANDAEXPRESS WWW.DOORDASH.COM", "Food", "Delivery/Takeout"),
    ("UBER EATS HELP.UBER.COM", "Food", "Delivery/Takeout"),
    # Transportation - fuel
    ("SHELL OIL 57544102001 AUSTIN TX", "Transportation", "Fuel"),
    ("CHEVRON 0099234 AUSTIN TX", "Transportation", "Fuel"),
    ("EXXONMOBIL 5723 HOUSTON TX", "Transportation", "Fuel"),
    ("BP#3458193 SHELL 7-ELEVEN MINNEAPOLIS MN", "Transportation", "Fuel"),
    # Transportation - rideshare / insurance
    ("LYFT *RIDE TUE 7PM 855-865-9553", "Transportation", "Rideshare"),
    ("UBER TRIP 4DKHX HELP.UBER.COM", "Transportation", "Rideshare"),
    ("GEICO AUTO PAYMENT 800-841-3000", "Transportation", "Auto Insurance"),
    ("AAA TEXAS AUTO INSURANCE", "Transportation", "Auto Insurance"),
    ("NATIONWIDE INSURANCE INS PREM", "Housing", "Insurance (Home/Renters)"),
    # Health / pharmacy
    ("WALGREENS #15642 AUSTIN TX", "Health", "Pharmacy"),
    ("CVS/PHARMACY #04230 AUSTIN TX", "Health", "Pharmacy"),
    # Shopping
    ("AMAZON.COM*ML19P34Z2 AMZN.COM/BILL", "Shopping", "Home Goods"),
    ("TARGET 00012423 AUSTIN TX", "Shopping", "Home Goods"),
    ("BEST BUY 00012345 AUSTIN TX", "Shopping", "Electronics"),
    ("NORDSTROM #0234 AUSTIN TX", "Shopping", "Clothing"),
    ("REI #234 AUSTIN TX", "Shopping", "Clothing"),
    ("HOME DEPOT, AUSTIN TX", "Housing", "Maintenance/Repairs"),
    # Income
    ("ACME CORP PAYROLL DIRECT DEP", "Income", "Salary/Wages"),
    ("GAMMA TECH PAYROLL DES:DIRECT DEP", "Income", "Salary/Wages"),
    ("BLUEBIRD CORP PAYROLL DIRECT DEP", "Income", "Salary/Wages"),
    ("AMAZON.COM REFUND ORDER#114-83", "Income", "Refunds"),
    # Financial / ATM / transfers
    ("CHASE ATM WITHDRAWAL 6TH ST", "Financial", "ATM Withdrawals"),
    ("BKOFAMERICA ATM 03/04 #00000123 WITHDRWL", "Financial", "ATM Withdrawals"),
    ("ONLINE TRANSFER TO CHASE SAV ...9012 03/28", "Financial", "Savings Transfer"),
    ("AUTOMATIC PAYMENT - THANK YOU", "Financial", "Credit Card Payments"),
    ("PAYMENT THANK YOU - WEB", "Financial", "Credit Card Payments"),
    # Travel
    ("SOUTHWEST AIRLINES 5262345678901 DALLAS TX", "Travel", "Flights"),
    ("AIRBNB * HMQ234XYZ AIRBNB.COM", "Travel", "Hotels/Lodging"),
    # Pets / misc
    ("PETCO #0234 AUSTIN TX", "Miscellaneous", "Pet Expenses"),
    ("AMC THEATRES 4 ONLINE", "Travel", "Activities"),
)


__all__ = ["GROUND_TRUTH"]
