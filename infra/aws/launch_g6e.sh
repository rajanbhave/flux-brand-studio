#!/usr/bin/env bash
set -euo pipefail

# Launch an AWS EC2 g6e GPU instance (default: On-Demand g6e.xlarge, SSM-first security).
# Usage:
#   AWS_PROFILE=your-profile bash infra/aws/launch_g6e.sh [--spot] [--instance-type g6e.xlarge|g6e.2xlarge]

PROFILE="${AWS_PROFILE:-}"
REGION="${AWS_REGION:-us-east-1}"
INSTANCE_TYPE="g6e.xlarge"
BILLING_MODE="on-demand"
IAM_INSTANCE_PROFILE=""
AZ=""
EBS_GB=150
PROJECT_TAG="flux-brand-studio"
RUN_ID="run-$(date -u +%Y%m%d%H%M%S)-$$"
STATE_FILE=".aws-run-${RUN_ID}.json"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --profile) PROFILE="$2"; shift 2 ;;
    --region) REGION="$2"; shift 2 ;;
    --instance-type) INSTANCE_TYPE="$2"; shift 2 ;;
    --iam-instance-profile) IAM_INSTANCE_PROFILE="$2"; shift 2 ;;
    --az) AZ="$2"; shift 2 ;;
    --spot) BILLING_MODE="spot"; shift ;;
    --on-demand) BILLING_MODE="on-demand"; shift ;;
    --ebs-gb) EBS_GB="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

if [[ -z "${PROFILE}" ]]; then
  echo "Error: AWS_PROFILE is empty. Export AWS_PROFILE or pass --profile <name>." >&2
  exit 1
fi

case "${INSTANCE_TYPE}" in
  g6e.xlarge) REQUIRED_VCPUS=4 ;;
  g6e.2xlarge) REQUIRED_VCPUS=8 ;;
  *) echo "Unsupported instance type: ${INSTANCE_TYPE} (use g6e.xlarge or g6e.2xlarge)" >&2; exit 1 ;;
esac

AWS_ARGS=(--profile "${PROFILE}" --region "${REGION}")

echo "[1/4] Checking G/VT vCPU service quota in ${REGION}..."
QUOTA_CODE="L-DB2E81BA"
if [[ "${BILLING_MODE}" == "spot" ]]; then
  QUOTA_CODE="L-3819A6DF"
fi
QUOTA_VAL="$(aws "${AWS_ARGS[@]}" service-quotas get-service-quota \
  --service-code ec2 --quota-code "${QUOTA_CODE}" \
  --query 'Quota.Value' --output text 2>/dev/null || echo "0")"
echo "  Quota ${QUOTA_CODE} value: ${QUOTA_VAL} vCPUs (required: ${REQUIRED_VCPUS})"
if awk -v q="${QUOTA_VAL}" -v req="${REQUIRED_VCPUS}" 'BEGIN { exit !(q + 0 < req) }'; then
  echo "Error: insufficient ${BILLING_MODE} G/VT vCPU quota (${QUOTA_VAL} < ${REQUIRED_VCPUS}). Request a quota increase first." >&2
  exit 1
fi

echo "[2/4] Resolving latest AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04)..."
AMI_ID="$(aws "${AWS_ARGS[@]}" ssm get-parameter \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query 'Parameter.Value' --output text)"
echo "  AMI ID: ${AMI_ID}"

MARKET_ARGS=()
if [[ "${BILLING_MODE}" == "spot" ]]; then
  MARKET_ARGS=(--instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}')
fi

IAM_ARGS=()
if [[ -n "${IAM_INSTANCE_PROFILE}" ]]; then
  IAM_ARGS=(--iam-instance-profile "Name=${IAM_INSTANCE_PROFILE}")
fi

AZ_ARGS=()
if [[ -n "${AZ}" ]]; then
  AZ_ARGS=(--placement "AvailabilityZone=${AZ}")
fi

echo "[3/4] Launching ${INSTANCE_TYPE} (${BILLING_MODE}, ${EBS_GB}GB gp3, RunId=${RUN_ID})..."
INSTANCE_ID="$(aws "${AWS_ARGS[@]}" ec2 run-instances \
  --image-id "${AMI_ID}" \
  --instance-type "${INSTANCE_TYPE}" \
  --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":${EBS_GB},\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
  --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=${PROJECT_TAG}-${RUN_ID}},{Key=Project,Value=${PROJECT_TAG}},{Key=RunId,Value=${RUN_ID}}]" "ResourceType=volume,Tags=[{Key=Project,Value=${PROJECT_TAG}},{Key=RunId,Value=${RUN_ID}}]" \
  ${MARKET_ARGS[@]+"${MARKET_ARGS[@]}"} \
  ${IAM_ARGS[@]+"${IAM_ARGS[@]}"} \
  ${AZ_ARGS[@]+"${AZ_ARGS[@]}"} \
  --query 'Instances[0].InstanceId' --output text)"

# Persist run state immediately before waiting so teardown can recover even if wait fails.
cat > "${STATE_FILE}" <<EOF
{
  "run_id": "${RUN_ID}",
  "instance_id": "${INSTANCE_ID}",
  "instance_type": "${INSTANCE_TYPE}",
  "billing_mode": "${BILLING_MODE}",
  "region": "${REGION}",
  "ami_id": "${AMI_ID}"
}
EOF

echo "[4/4] Waiting for instance ${INSTANCE_ID} to reach running state..."
aws "${AWS_ARGS[@]}" ec2 wait instance-running --instance-ids "${INSTANCE_ID}"

echo ""
echo "Instance ready: ${INSTANCE_ID} (state recorded in ${STATE_FILE})"
echo ""
echo "Next steps (requires an IAM instance profile with AmazonSSMManagedInstanceCore attached to EC2):"
echo "  1. Open SSM session: aws --profile ${PROFILE} --region ${REGION} ssm start-session --target ${INSTANCE_ID}"
echo "  2. Port-forward local 8000 safely via SSM:"
echo "     aws --profile ${PROFILE} --region ${REGION} ssm start-session --target ${INSTANCE_ID} --document-name AWS-StartPortForwardingSession --parameters '{\"portNumber\":[\"8000\"],\"localPortNumber\":[\"8000\"]}'"
echo "  3. Teardown when finished:"
echo "     AWS_PROFILE=${PROFILE} bash infra/aws/teardown_g6e.sh --region ${REGION} --run-id ${RUN_ID} --yes"
