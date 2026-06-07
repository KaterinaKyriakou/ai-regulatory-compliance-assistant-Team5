from datetime import datetime

def parse_pdf_date(date_str: str) -> datetime | None:
    if not date_str:
        return None

    if date_str.startswith("D:"):
        date_str = date_str[2:]

        # D:20160502113414+02'00
        if "+" in date_str:
            date_str = date_str.replace("'", "")
            return datetime.strptime(
                date_str,
                "%Y%m%d%H%M%S%z"
            )

        # D:20160502113414
        return datetime.strptime(
            date_str,
            "%Y%m%d%H%M%S"
        )

    return None