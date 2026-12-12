#!/usr/bin/env bash
set -euo pipefail

# Safely terminate an EC2 instance created by launch_g6e.sh and verify EBS cleanup.
PROFILE="${AWS_PROFILE:-}"
REGION="${AWS_REGION:-us-east-1}"
RUN_ID=""
ALL_PROJECT_RUNS="false"
AUTO_YES="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --run-id) RUN_ID="$2"; shift 2 ;;
    --all-project-runs) ALL_PROJECT_RUNS="true"; shift ;;
    --yes|-y) AUTO_YES="true"; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${PROFILE}" ]]; then
  echo "Error: AWS_PROFILE is empty. Export AWS_PROFILE or pass --profile <name>." >&2
  exit 1
fi

if [[ -z "${RUN_ID}" && "${ALL_PROJECT_RUNS}" != "true" ]]; then
  echo "Error: pass --run-id <run-id> (from .aws-run-*.json), or pass --all-project-runs explicitly." >&2
  exit 1
fi

AWS_ARGS=(--profile "${PROFILE}" --region "${REGION}")
FILTERS="Name=tag:Project,Values=flux-brand-studio Name=instance-state-name,Values=pending,running,stopping,stopped"
VOL_FILTERS="Name=tag:Project,Values=flux-brand-studio Name=status,Values=available"
if [[ -n "${RUN_ID}" ]]; then
  FILTERS="${FILTERS} Name=tag:RunId,Values=${RUN_ID}"
  VOL_FILTERS="${VOL_FILTERS} Name=tag:RunId,Values=${RUN_ID}"
fi

INSTANCE_IDS="$(aws "${AWS_ARGS[@]}" ec2 describe-instances \
  --filters ${FILTERS} \
  --query 'Reservations[].Instances[].InstanceId' \
  --output text)"

if [[ -z "${INSTANCE_IDS}" || "${INSTANCE_IDS}" == "None" ]]; then
  echo "No matching flux-brand-studio EC2 instances found in ${REGION}."
else
  echo "Found instances to terminate: ${INSTANCE_IDS}"
  if [[ "${AUTO_YES}" != "true" ]]; then
    read -r -p "Terminate these instances? [y/N] " REPLY
    if [[ ! "${REPLY}" =~ ^[Yy]$ ]]; then
      echo "Aborted."
      exit 0
    fi
  fi

  aws "${AWS_ARGS[@]}" ec2 terminate-instances --instance-ids ${INSTANCE_IDS} >/dev/null
  echo "Waiting for termination..."
  aws "${AWS_ARGS[@]}" ec2 wait instance-terminated --instance-ids ${INSTANCE_IDS}
fi

VOL_IDS="$(aws "${AWS_ARGS[@]}" ec2 describe-volumes \
  --filters ${VOL_FILTERS} \
  --query 'Volumes[].VolumeId' --output text)"

if [[ -n "${VOL_IDS}" && "${VOL_IDS}" != "None" ]]; then
  echo "Error: unattached volumes remaining: ${VOL_IDS}" >&2
  exit 1
fi

echo "Cleanup verified: no active instances or orphaned volumes remain."
