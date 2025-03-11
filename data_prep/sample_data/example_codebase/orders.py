"""
Internal order management module.
Coordinates between the ORM, PaymentService, and NotificationService.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Optional

from internal.db import db
from internal.models import Order, OrderItem, User
from internal.enums import OrderStatus, PaymentStatus
from internal.exceptions import OrderNotFoundError, InvalidStatusTransitionError
from internal.services.payment import PaymentService
from internal.services.notification import NotificationService

logger = logging.getLogger(__name__)

VALID_TRANSITIONS = {
    OrderStatus.PENDING: {OrderStatus.PROCESSING, OrderStatus.CANCELLED},
    OrderStatus.PROCESSING: {OrderStatus.FULFILLED, OrderStatus.CANCELLED},
    OrderStatus.FULFILLED: set(),
    OrderStatus.CANCELLED: set(),
}


def create_order(user_id: int, items: List[dict], shipping_address: str) -> Order:
    """
    Creates a new order for the given user with the provided line items.

    Initializes the order in PENDING status, persists all line items,
    and triggers a payment pre-authorization via PaymentService.

    Args:
        user_id: Primary key of the user placing the order.
        items: List of dicts with keys 'sku', 'quantity', and 'unit_price'.
        shipping_address: Full shipping address string.

    Returns:
        The newly created Order ORM object.

    Raises:
        ValueError: If the items list is empty.
    """
    if not items:
        raise ValueError("Cannot create an order with no items.")

    order = Order(
        user_id=user_id,
        status=OrderStatus.PENDING,
        shipping_address=shipping_address,
        created_at=datetime.utcnow(),
    )
    db.session.add(order)
    db.session.flush()

    for item_data in items:
        item = OrderItem(
            order_id=order.id,
            sku=item_data["sku"],
            quantity=item_data["quantity"],
            unit_price=item_data["unit_price"],
        )
        db.session.add(item)

    db.session.commit()
    logger.info("Created order %s for user %s (%d items)", order.id, user_id, len(items))
    PaymentService.pre_authorize(order_id=order.id, amount=calculate_order_total(order.id))
    return order


def get_order(order_id: int) -> Order:
    """
    Retrieves a single order by primary key, including its line items.

    Args:
        order_id: Integer primary key of the order.

    Returns:
        The Order ORM object with eagerly loaded items.

    Raises:
        OrderNotFoundError: If no order matches the given ID.
    """
    order = (
        db.session.query(Order)
        .filter(Order.id == order_id)
        .first()
    )
    if not order:
        raise OrderNotFoundError(f"No order found with id={order_id}.")
    return order


def cancel_order(order_id: int, reason: str = "") -> Order:
    """
    Cancels an order if it is in a cancellable state.

    Validates the status transition, voids any pre-authorized payment,
    and sends a cancellation notification to the user.

    Args:
        order_id: Primary key of the order to cancel.
        reason: Optional human-readable reason for cancellation.

    Returns:
        The updated Order ORM object with status CANCELLED.

    Raises:
        OrderNotFoundError: If the order does not exist.
        InvalidStatusTransitionError: If the order cannot be cancelled from its current status.
    """
    order = get_order(order_id)
    _assert_valid_transition(order.status, OrderStatus.CANCELLED)

    order.status = OrderStatus.CANCELLED
    order.cancel_reason = reason
    order.updated_at = datetime.utcnow()
    db.session.commit()

    PaymentService.void_authorization(order_id=order_id)
    NotificationService.send(
        user_id=order.user_id,
        template="order_cancelled",
        context={"order_id": order_id, "reason": reason},
    )
    logger.info("Cancelled order %s. Reason: %s", order_id, reason or "not provided")
    return order


def update_order_status(order_id: int, new_status: OrderStatus) -> Order:
    """
    Transitions an order to a new status after validating the state machine.

    On FULFILLED transition, charges the pre-authorized payment and sends
    a fulfillment notification.

    Args:
        order_id: Primary key of the order to update.
        new_status: The target OrderStatus.

    Returns:
        The updated Order ORM object.

    Raises:
        OrderNotFoundError: If the order does not exist.
        InvalidStatusTransitionError: If the transition is not allowed.
    """
    order = get_order(order_id)
    _assert_valid_transition(order.status, new_status)

    order.status = new_status
    order.updated_at = datetime.utcnow()
    db.session.commit()

    if new_status == OrderStatus.FULFILLED:
        total = calculate_order_total(order_id)
        PaymentService.charge(order_id=order_id, amount=total)
        NotificationService.send(
            user_id=order.user_id,
            template="order_fulfilled",
            context={"order_id": order_id, "total": total},
        )

    logger.info("Order %s status → %s", order_id, new_status.value)
    return order


def list_orders_by_user(user_id: int, page: int = 1, limit: int = 20) -> List[Order]:
    """
    Returns a paginated list of orders for a specific user.

    Results are ordered by creation date descending (most recent first).

    Args:
        user_id: Primary key of the user whose orders to list.
        page: 1-based page number.
        limit: Maximum number of records per page.

    Returns:
        A list of Order ORM objects belonging to the user.
    """
    offset = (page - 1) * limit
    orders = (
        db.session.query(Order)
        .filter(Order.user_id == user_id)
        .order_by(Order.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return orders


def list_orders_by_status(status: OrderStatus, page: int = 1, limit: int = 50) -> List[Order]:
    """
    Returns a paginated list of orders filtered by status.

    Useful for operational dashboards to see orders needing attention.

    Args:
        status: The OrderStatus to filter on.
        page: 1-based page number.
        limit: Maximum records per page.

    Returns:
        A list of Order ORM objects with the given status.
    """
    offset = (page - 1) * limit
    orders = (
        db.session.query(Order)
        .filter(Order.status == status)
        .order_by(Order.created_at.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return orders


def calculate_order_total(order_id: int) -> float:
    """
    Computes the total cost of an order by summing quantity × unit_price for all items.

    Does not apply discounts or taxes — those are handled by the billing service.

    Args:
        order_id: Primary key of the order.

    Returns:
        Float representing the gross total in the account currency.

    Raises:
        OrderNotFoundError: If the order does not exist.
    """
    order = get_order(order_id)
    total = sum(item.quantity * item.unit_price for item in order.items)
    return round(total, 2)


def get_order_summary(order_id: int) -> dict:
    """
    Returns a lightweight summary dict for an order without loading all relations.

    Used by list endpoints that need basic metadata without full item details.

    Args:
        order_id: Primary key of the order.

    Returns:
        Dict with keys: id, user_id, status, total, item_count, created_at.

    Raises:
        OrderNotFoundError: If the order does not exist.
    """
    order = get_order(order_id)
    return {
        "id": order.id,
        "user_id": order.user_id,
        "status": order.status.value,
        "total": calculate_order_total(order_id),
        "item_count": len(order.items),
        "created_at": order.created_at.isoformat(),
    }


def _assert_valid_transition(current: OrderStatus, target: OrderStatus) -> None:
    """
    Raises InvalidStatusTransitionError if moving from current to target is not allowed.

    Args:
        current: The current OrderStatus.
        target: The desired target OrderStatus.

    Raises:
        InvalidStatusTransitionError: If the transition is not in VALID_TRANSITIONS.
    """
    if target not in VALID_TRANSITIONS.get(current, set()):
        raise InvalidStatusTransitionError(
            f"Cannot transition order from {current.value} to {target.value}."
        )
