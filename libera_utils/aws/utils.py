"""Helper functions for AWS access"""

import logging
import re

import boto3

logger = logging.getLogger(__name__)

# Partial name used to uniquely identify the SDC central EventBridge bus by regex search (see find_*_by_partial_name).
# Both the manual ingest (s3-utils put) and manual processing flows emit events to this single bus.
SDC_EVENT_BUS_PARTIAL_NAME = "LiberaSDCEventBus"


def _session_region(boto_session: boto3.Session) -> str:
    """Return the AWS region configured for the session, raising a clear error if none is set.

    Region is intentionally taken from the user's AWS configuration (profile, ``AWS_REGION``/``AWS_DEFAULT_REGION``,
    or instance metadata) rather than hard-coded, so it follows the caller's environment. A session with no region
    resolved cannot address regional resources (ECR, EventBridge, Batch), so this raises rather than silently
    guessing one.

    Parameters
    ----------
    boto_session : boto3.Session
        The session whose region should be used.

    Returns
    -------
    str
        The resolved AWS region name (e.g. ``"us-west-2"``).

    Raises
    ------
    ValueError
        If the session has no region configured.
    """
    region = boto_session.region_name
    if not region:
        raise ValueError(
            "No AWS region is configured. Set a region in your AWS profile, or via the AWS_REGION / "
            "AWS_DEFAULT_REGION environment variable, and re-run."
        )
    return region


def _single_match_by_partial_name(partial_name: str, names: list[str], *, resource_description: str) -> str:
    """Return the single name matching partial_name, raising if zero or more than one match is found.

    Parameters
    ----------
    partial_name : str
        Literal substring to search for within each candidate name. Regex metacharacters are escaped, so the match
        is a plain substring match (not a regex).
    names : list of str
        Candidate names to search.
    resource_description : str
        Human-readable singular description of the resource (e.g. "bucket"), used in the error message.

    Returns
    -------
    str
        The single matching name.
    """
    name_pattern = re.compile(re.escape(partial_name))
    matches = [name for name in names if name_pattern.search(name)]
    if len(matches) != 1:
        raise ValueError(
            f"Error finding a single {resource_description} matching name {partial_name}. "
            f"Found {len(matches)} matches: {matches}"
        )
    return matches.pop()


def find_bucket_in_account_by_partial_name(boto_session: boto3.Session, partial_name: str) -> str:
    """Finds a bucket by substring match to the bucket name. Raises if zero or more than one bucket matches."""
    s3 = boto_session.client("s3")
    response = s3.list_buckets()
    return _single_match_by_partial_name(
        partial_name, [b["Name"] for b in response["Buckets"]], resource_description="bucket"
    )


def find_event_bus_in_account_by_partial_name(boto_session: boto3.Session, partial_name: str) -> str:
    """Finds an EventBridge event bus by substring match to its name. Raises if zero or more than one bus matches."""
    events = boto_session.client("events")
    response = events.list_event_buses()
    return _single_match_by_partial_name(
        partial_name, [bus["Name"] for bus in response["EventBuses"]], resource_description="event bus"
    )


def find_dynamodb_table_in_account_by_partial_name(boto_session: boto3.Session, partial_name: str) -> str:
    """Finds a DynamoDB table by substring match to its name. Raises if zero or more than one table matches."""
    dynamodb = boto_session.client("dynamodb")
    table_names: list[str] = []
    paginator = dynamodb.get_paginator("list_tables")
    for page in paginator.paginate():
        table_names.extend(page["TableNames"])
    return _single_match_by_partial_name(partial_name, table_names, resource_description="DynamoDB table")
