#!/usr/bin/env python

"""
Amazon Orders Tool - AI-optimized interface for amazon-orders library.

Designed to be invoked by an AI agent as a tool. All output is structured JSON.
Errors are written as JSON to stderr with a non-zero exit code.
No interactive prompts are used; credentials must be supplied via flags or env vars.

Exit codes:
  0  Success
  1  Application error (auth failure, parse error, etc.)
  2  Usage error (bad arguments)

Environment variables (can be set in a .env file):
  AMAZON_USERNAME  Amazon account email
  AMAZON_PASSWORD  Amazon account password
"""

__copyright__ = "Copyright (c) 2024-2025 Alex Laird"
__license__ = "MIT"

import argparse
import datetime
import json
import os
import sys
from typing import Any, Optional
from zoneinfo import ZoneInfo

from dotenv import load_dotenv

load_dotenv()

from amazonorders import __version__
from amazonorders.conf import AmazonOrdersConfig
from amazonorders.entity.item import Item
from amazonorders.entity.order import Order
from amazonorders.entity.shipment import Shipment
from amazonorders.entity.transaction import Transaction
from amazonorders.exception import AmazonOrdersAuthRedirectError, AmazonOrdersError
from amazonorders.orders import AmazonOrders
from amazonorders.session import AmazonSession, IODefault
from amazonorders.transactions import AmazonTransactions


class IOSilent(IODefault):
    """Suppresses all interactive I/O. Raises on any prompt attempt."""

    def echo(self, msg: str, fg: Optional[str] = None, **kwargs: Any) -> None:
        # Discard all progress/status messages; they would pollute JSON stdout.
        pass

    def prompt(self, msg: str, type: Optional[Any] = None, **kwargs: Any) -> Any:
        _fatal(
            f"Interactive prompt requested ('{msg}') but this tool does not support "
            "interactive input. Supply credentials via --username/--password or "
            "AMAZON_USERNAME/AMAZON_PASSWORD env vars, and ensure a valid session exists.",
            code=2,
        )


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

def _out(data: Any) -> None:
    """Write structured data as JSON to stdout."""
    print(json.dumps(data, default=_json_default), flush=True)


def _fatal(message: str, error_type: str = "error", code: int = 1) -> None:
    """Write a JSON error to stderr and exit."""
    json.dump({"error_type": error_type, "error": message}, sys.stderr, default=_json_default)
    sys.stderr.write("\n")
    sys.stderr.flush()
    sys.exit(code)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (datetime.date, datetime.datetime)):
        return obj.isoformat()
    raise TypeError(f"Object of type {type(obj)} is not JSON serializable")


# ---------------------------------------------------------------------------
# Entity serializers
# ---------------------------------------------------------------------------

def _serialize_item(item: Item) -> dict:
    return {
        "title": item.title,
        "link": item.link,
        "price": item.price,
        "quantity": item.quantity,
        "condition": item.condition,
        "seller": item.seller.name if item.seller else None,
        "return_eligible_date": item.return_eligible_date,
        "image_link": item.image_link,
    }


def _serialize_shipment(shipment: Shipment) -> dict:
    return {
        "delivery_status": shipment.delivery_status,
        "tracking_link": shipment.tracking_link,
        "items": [_serialize_item(i) for i in shipment.items],
    }


def _serialize_order(order: Order, config: AmazonOrdersConfig) -> dict:
    return {
        "order_number": order.order_number,
        "order_placed_date": order.order_placed_date,
        "grand_total": order.grand_total,
        "order_details_link": order.order_details_link,
        "full_details": order.full_details,
        "index": order.index,
        "recipient": str(order.recipient) if order.recipient else None,
        "payment_method": order.payment_method,
        "payment_method_last_4": order.payment_method_last_4,
        "subtotal": order.subtotal,
        "shipping_total": order.shipping_total,
        "free_shipping": order.free_shipping,
        "promotion_applied": order.promotion_applied,
        "coupon_savings": order.coupon_savings,
        "reward_points": order.reward_points,
        "subscription_discount": order.subscription_discount,
        "total_before_tax": order.total_before_tax,
        "estimated_tax": order.estimated_tax,
        "refund_total": order.refund_total,
        "multibuy_discount": order.multibuy_discount,
        "amazon_discount": order.amazon_discount,
        "gift_card": order.gift_card,
        "gift_wrap": order.gift_wrap,
        "shipments": [_serialize_shipment(s) for s in order.shipments],
        "items": [_serialize_item(i) for i in order.items],
    }


def _serialize_transaction(txn: Transaction, config: AmazonOrdersConfig) -> dict:
    return {
        "completed_date": txn.completed_date,
        "order_number": txn.order_number,
        "grand_total": txn.grand_total,
        "is_refund": txn.is_refund,
        "payment_method": txn.payment_method,
        "seller": txn.seller,
        "order_details_link": txn.order_details_link,
    }


# ---------------------------------------------------------------------------
# Session helpers
# ---------------------------------------------------------------------------

def _build_session(args: argparse.Namespace, config: AmazonOrdersConfig) -> AmazonSession:
    username = args.username or os.environ.get("AMAZON_USERNAME")
    password = args.password or os.environ.get("AMAZON_PASSWORD")
    return AmazonSession(username, password, debug=False, io=IOSilent(), config=config)


def _login(session: AmazonSession) -> None:
    try:
        session.login()
    except AmazonOrdersAuthRedirectError:
        _fatal(
            "Amazon redirected to login, which likely means the persisted session is stale. "
            "It has been logged out. Run the 'login' command to reauthenticate.",
            error_type="auth_redirect_error",
        )
    except AmazonOrdersError as e:
        _fatal(str(e), error_type="auth_error")


# ---------------------------------------------------------------------------
# Subcommand handlers
# ---------------------------------------------------------------------------

def cmd_history(args: argparse.Namespace, config: AmazonOrdersConfig) -> None:
    session = _build_session(args, config)
    _login(session)

    exclusive = [bool(args.year), args.last_30_days, args.last_3_months]
    if sum(exclusive) > 1:
        _fatal(
            "Only one of --last-30-days, --last-3-months, or --year may be used at a time.",
            error_type="usage_error",
            code=2,
        )

    time_filter = None
    year = args.year
    if args.last_30_days:
        time_filter = "last30"
    elif args.last_3_months:
        time_filter = "months-3"
    elif year is None:
        year = datetime.date.today().year

    amazon_orders = AmazonOrders(session, config=config)

    orders = []
    try:
        for o in amazon_orders.get_order_history(
            year=year,
            start_index=args.start_index,
            full_details=args.full_details,
            keep_paging=not args.single_page,
            time_filter=time_filter,
        ):
            orders.append(_serialize_order(o, config))
    except AmazonOrdersAuthRedirectError:
        _fatal(
            "Amazon redirected to login mid-fetch. Session may have expired. Try logging in again.",
            error_type="auth_redirect_error",
        )
    except AmazonOrdersError as e:
        _fatal(str(e))

    _out({
        "command": "history",
        "filter": time_filter or str(year),
        "full_details": args.full_details,
        "count": len(orders),
        "orders": orders,
    })


def cmd_order(args: argparse.Namespace, config: AmazonOrdersConfig) -> None:
    session = _build_session(args, config)
    _login(session)

    amazon_orders = AmazonOrders(session, config=config)

    try:
        o = amazon_orders.get_order(args.order_id)
    except AmazonOrdersAuthRedirectError:
        _fatal(
            "Amazon redirected to login. Session may have expired. Try logging in again.",
            error_type="auth_redirect_error",
        )
    except AmazonOrdersError as e:
        _fatal(str(e))

    _out({
        "command": "order",
        "order": _serialize_order(o, config),
    })


def cmd_transactions(args: argparse.Namespace, config: AmazonOrdersConfig) -> None:
    session = _build_session(args, config)
    _login(session)

    amazon_transactions = AmazonTransactions(session, config=config)

    txns = []
    try:
        for t in amazon_transactions.get_transactions(days=args.days):
            txns.append(_serialize_transaction(t, config))
    except AmazonOrdersAuthRedirectError:
        _fatal(
            "Amazon redirected to login mid-fetch. Session may have expired. Try logging in again.",
            error_type="auth_redirect_error",
        )
    except AmazonOrdersError as e:
        _fatal(str(e))

    _out({
        "command": "transactions",
        "days": args.days,
        "count": len(txns),
        "transactions": txns,
    })


def cmd_returns(args: argparse.Namespace, config: AmazonOrdersConfig) -> None:
    session = _build_session(args, config)
    _login(session)

    exclusive = [bool(args.year), args.last_30_days, args.last_3_months]
    if sum(exclusive) > 1:
        _fatal(
            "Only one of --last-30-days, --last-3-months, or --year may be used at a time.",
            error_type="usage_error",
            code=2,
        )

    time_filter = None
    year = args.year
    if args.last_30_days:
        time_filter = "last30"
    elif args.last_3_months:
        time_filter = "months-3"
    elif year is None:
        time_filter = "months-3"  # sensible default for returns queries

    amazon_orders = AmazonOrders(session, config=config)

    today = datetime.datetime.now(ZoneInfo("America/Los_Angeles")).date()
    returnable = []
    try:
        for o in amazon_orders.get_order_history(
            year=year,
            full_details=True,
            keep_paging=True,
            time_filter=time_filter,
        ):
            for item in o.items:
                if item.return_eligible_date is None:
                    continue
                if not args.include_expired and item.return_eligible_date < today:
                    continue
                returnable.append({
                    "order_number": o.order_number,
                    "order_placed_date": o.order_placed_date,
                    "order_details_link": o.order_details_link,
                    "item": item.title,
                    "item_link": item.link,
                    "item_price": item.price,
                    "item_image_link": item.image_link,
                    "return_by": item.return_eligible_date,
                    "expired": item.return_eligible_date < today,
                })
    except AmazonOrdersAuthRedirectError:
        _fatal(
            "Amazon redirected to login mid-fetch. Session may have expired. Try logging in again.",
            error_type="auth_redirect_error",
        )
    except AmazonOrdersError as e:
        _fatal(str(e))

    returnable.sort(key=lambda x: x["return_by"])

    _out({
        "command": "returns",
        "filter": time_filter or str(year),
        "as_of": today,
        "count": len(returnable),
        "items": returnable,
    })


def cmd_check_session(args: argparse.Namespace, config: AmazonOrdersConfig) -> None:
    session = _build_session(args, config)
    _out({
        "command": "check_session",
        "session_exists": session.auth_cookies_stored(),
    })


def cmd_login(args: argparse.Namespace, config: AmazonOrdersConfig) -> None:
    session = _build_session(args, config)

    if session.auth_cookies_stored():
        _out({
            "command": "login",
            "success": True,
            "note": "A persisted session already exists. Call 'logout' first to change users.",
        })
        return

    _login(session)
    _out({"command": "login", "success": True})


def cmd_logout(args: argparse.Namespace, config: AmazonOrdersConfig) -> None:
    session = _build_session(args, config)
    session.logout()
    _out({"command": "logout", "success": True})


def cmd_version(_args: argparse.Namespace, _config: AmazonOrdersConfig) -> None:
    import platform
    _out({"command": "version", "amazon_orders_version": __version__, "python_version": platform.python_version()})


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="amazon_orders_tool",
        description=(
            "AI-optimized Amazon Orders tool. All output is JSON. "
            "Credentials can be supplied via --username/--password or "
            "AMAZON_USERNAME/AMAZON_PASSWORD env vars."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--username", help="Amazon account email (or set AMAZON_USERNAME).")
    parser.add_argument("--password", help="Amazon account password (or set AMAZON_PASSWORD).")
    parser.add_argument("--config-path", dest="config_path", help="Path to the amazon-orders config file.")

    sub = parser.add_subparsers(dest="command", required=True)

    # history
    p_hist = sub.add_parser("history", help="Get order history for a time period.")
    p_hist.add_argument("--year", type=int, default=None,
                        help="Year to fetch. Defaults to current year if no time filter specified.")
    p_hist.add_argument("--last-30-days", dest="last_30_days", action="store_true",
                        help="Fetch the last 30 days of orders.")
    p_hist.add_argument("--last-3-months", dest="last_3_months", action="store_true",
                        help="Fetch the past 3 months of orders.")
    p_hist.add_argument("--start-index", dest="start_index", default=None,
                        help="Index of the order from which to start fetching.")
    p_hist.add_argument("--single-page", dest="single_page", action="store_true",
                        help="Fetch only one page of results.")
    p_hist.add_argument("--full-details", dest="full_details", action="store_true",
                        help="Fetch full details for each order (one extra request per order).")

    # order
    p_order = sub.add_parser("order", help="Get full details for a specific order ID.")
    p_order.add_argument("order_id", help="The Amazon order ID (e.g. 112-1234567-1234567).")

    # returns
    p_ret = sub.add_parser("returns", help="List items still eligible for return, sorted by return deadline.")
    p_ret.add_argument("--year", type=int, default=None,
                       help="Year to search. Defaults to past 3 months if no time filter specified.")
    p_ret.add_argument("--last-30-days", dest="last_30_days", action="store_true",
                       help="Search the last 30 days of orders.")
    p_ret.add_argument("--last-3-months", dest="last_3_months", action="store_true",
                       help="Search the past 3 months of orders.")
    p_ret.add_argument("--include-expired", dest="include_expired", action="store_true",
                       help="Also include items whose return window has already closed.")

    # transactions
    p_txn = sub.add_parser("transactions", help="Get transaction history.")
    p_txn.add_argument("--days", type=int, default=365,
                       help="Number of days of transaction history to retrieve (default: 365).")

    # check-session
    sub.add_parser("check-session", help="Check if a persisted session exists.")

    # login
    sub.add_parser("login", help="Log in and persist session cookies.")

    # logout
    sub.add_parser("logout", help="Log out and clear session cookies.")

    # version
    sub.add_parser("version", help="Print version info as JSON.")

    return parser


_COMMAND_HANDLERS = {
    "history": cmd_history,
    "order": cmd_order,
    "returns": cmd_returns,
    "transactions": cmd_transactions,
    "check-session": cmd_check_session,
    "login": cmd_login,
    "logout": cmd_logout,
    "version": cmd_version,
}


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    config = AmazonOrdersConfig(config_path=args.config_path)

    handler = _COMMAND_HANDLERS.get(args.command)
    if handler is None:
        _fatal(f"Unknown command: {args.command}", error_type="usage_error", code=2)

    handler(args, config)


if __name__ == "__main__":
    main()
