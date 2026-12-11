#!/usr/bin/env bash
set -euo pipefail

STACK_NAME="${STACK_NAME:-packing}"
AWS_REGION="${AWS_REGION:-us-east-1}"

cd "$(dirname "$0")/.."

if [[ "${SKIP_BUILD:-0}" != "1" ]]; then
  MPLCONFIGDIR=/tmp/mpl .venv/bin/python scripts/build_site.py
fi

aws cloudformation deploy \
  --stack-name "$STACK_NAME" \
  --template-file infra/template.yaml \
  --region "$AWS_REGION" \
  --no-fail-on-empty-changeset

BUCKET_NAME="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$AWS_REGION" --query 'Stacks[0].Outputs[?OutputKey==`BucketName`].OutputValue' --output text)"
DISTRIBUTION_ID="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$AWS_REGION" --query 'Stacks[0].Outputs[?OutputKey==`DistributionId`].OutputValue' --output text)"
SITE_URL="$(aws cloudformation describe-stacks --stack-name "$STACK_NAME" --region "$AWS_REGION" --query 'Stacks[0].Outputs[?OutputKey==`SiteUrl`].OutputValue' --output text)"

aws s3 sync dist/ "s3://${BUCKET_NAME}" --delete --region "$AWS_REGION"
aws cloudfront create-invalidation --distribution-id "$DISTRIBUTION_ID" --paths '/*' >/dev/null

echo "Deployed to ${SITE_URL}"
curl -fsSI "$SITE_URL" | head -n 5
