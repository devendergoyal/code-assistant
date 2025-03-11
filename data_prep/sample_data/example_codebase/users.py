"""
Internal user management module.
Uses the company ORM (db.session) and internal role definitions.
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import List, Optional

from internal.db import db
from internal.models import User
from internal.enums import UserRole
from internal.exceptions import UserNotFoundError, DuplicateEmailError

logger = logging.getLogger(__name__)


def create_user(name: str, email: str, role: UserRole) -> User:
    """
    Creates a new user in the system with the specified role.

    Validates that the email is not already registered before inserting.
    Commits the new user to the database and returns the created record.

    Args:
        name: Full display name of the user.
        email: Unique email address used for login.
        role: Initial role assigned to the user (ADMIN, EDITOR, or VIEWER).

    Returns:
        The newly created User ORM object.

    Raises:
        DuplicateEmailError: If the email address already exists in the system.
    """
    existing = db.session.query(User).filter(User.email == email).first()
    if existing:
        raise DuplicateEmailError(f"Email {email!r} is already registered.")

    user = User(
        name=name,
        email=email,
        role=role,
        is_active=True,
        created_at=datetime.utcnow(),
    )
    db.session.add(user)
    db.session.commit()
    logger.info("Created user %s with role %s", user.id, role.value)
    return user


def get_user_by_id(user_id: int) -> User:
    """
    Retrieves a single user record by primary key.

    Args:
        user_id: Integer primary key of the user.

    Returns:
        The User ORM object matching the given ID.

    Raises:
        UserNotFoundError: If no user exists with the given ID.
    """
    user = db.session.query(User).filter(User.id == user_id).first()
    if not user:
        raise UserNotFoundError(f"No user found with id={user_id}.")
    return user


def get_user_by_email(email: str) -> User:
    """
    Retrieves a single user record by email address.

    Performs a case-insensitive lookup against the users table.

    Args:
        email: The email address to look up.

    Returns:
        The matching User ORM object.

    Raises:
        UserNotFoundError: If no user has the given email.
    """
    user = (
        db.session.query(User)
        .filter(User.email == email.lower())
        .first()
    )
    if not user:
        raise UserNotFoundError(f"No user found with email={email!r}.")
    return user


def update_user_role(user_id: int, new_role: UserRole) -> User:
    """
    Updates the role of an existing user.

    Fetches the user, applies the role change, and commits the update.
    Logs the transition from old role to new role for audit purposes.

    Args:
        user_id: Primary key of the user to modify.
        new_role: The new UserRole value to assign.

    Returns:
        The updated User ORM object.

    Raises:
        UserNotFoundError: If no user exists with the given ID.
    """
    user = get_user_by_id(user_id)
    old_role = user.role
    user.role = new_role
    user.updated_at = datetime.utcnow()
    db.session.commit()
    logger.info("User %s role changed: %s → %s", user_id, old_role.value, new_role.value)
    return user


def deactivate_user(user_id: int) -> User:
    """
    Marks a user account as inactive without deleting the record.

    Sets is_active=False and records the deactivation timestamp.
    Inactive users cannot authenticate but their data is preserved.

    Args:
        user_id: Primary key of the user to deactivate.

    Returns:
        The updated User ORM object with is_active=False.

    Raises:
        UserNotFoundError: If no user exists with the given ID.
    """
    user = get_user_by_id(user_id)
    user.is_active = False
    user.deactivated_at = datetime.utcnow()
    db.session.commit()
    logger.info("Deactivated user %s", user_id)
    return user


def reactivate_user(user_id: int) -> User:
    """
    Restores an inactive user account to active status.

    Clears the deactivated_at timestamp and sets is_active=True.

    Args:
        user_id: Primary key of the user to reactivate.

    Returns:
        The updated User ORM object with is_active=True.

    Raises:
        UserNotFoundError: If no user exists with the given ID.
    """
    user = get_user_by_id(user_id)
    user.is_active = True
    user.deactivated_at = None
    user.updated_at = datetime.utcnow()
    db.session.commit()
    logger.info("Reactivated user %s", user_id)
    return user


def list_users_by_role(role: UserRole, page: int = 1, limit: int = 20) -> List[User]:
    """
    Returns a paginated list of active users filtered by role.

    Results are ordered by creation date descending (newest first).

    Args:
        role: The UserRole to filter on (ADMIN, EDITOR, or VIEWER).
        page: 1-based page number for pagination.
        limit: Maximum number of records to return per page.

    Returns:
        A list of User ORM objects matching the role, up to `limit` entries.
    """
    offset = (page - 1) * limit
    users = (
        db.session.query(User)
        .filter(User.role == role, User.is_active == True)
        .order_by(User.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return users


def search_users(query: str, page: int = 1, limit: int = 20) -> List[User]:
    """
    Searches users by name or email using a case-insensitive partial match.

    Args:
        query: Substring to search for in name or email fields.
        page: 1-based page number.
        limit: Number of results per page.

    Returns:
        A list of matching User ORM objects.
    """
    offset = (page - 1) * limit
    pattern = f"%{query.lower()}%"
    users = (
        db.session.query(User)
        .filter(
            db.or_(
                User.name.ilike(pattern),
                User.email.ilike(pattern),
            )
        )
        .order_by(User.name.asc())
        .offset(offset)
        .limit(limit)
        .all()
    )
    return users


def count_users_by_role(role: UserRole) -> int:
    """
    Returns the total count of active users for a given role.

    Useful for dashboard metrics and capacity planning.

    Args:
        role: The UserRole to count.

    Returns:
        Integer count of active users with the specified role.
    """
    return (
        db.session.query(User)
        .filter(User.role == role, User.is_active == True)
        .count()
    )
