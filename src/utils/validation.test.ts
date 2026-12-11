import assert from 'node:assert/strict';
import test from 'node:test';
import {
  buildAnalysisSummaryText,
  clampComparisonPercent,
  formatFileSize,
  formatModelScore,
  GRADCAM_BOUNDARY_NOTE,
  validateUltrasoundFile,
} from './validation';

test('validateUltrasoundFile checks extension, mime type, and 10 MB size cap', () => {
  assert.equal(
    validateUltrasoundFile({ name: 'scan.png', type: 'image/png', size: 2048 }).valid,
    true,
  );
  assert.equal(
    validateUltrasoundFile({ name: 'scan.jpg', type: 'image/jpeg', size: 1024 * 1024 }).valid,
    true,
  );

  const badType = validateUltrasoundFile({
    name: 'document.pdf',
    type: 'application/pdf',
    size: 2048,
  });
  assert.equal(badType.valid, false);

  const tooLarge = validateUltrasoundFile({
    name: 'huge.png',
    type: 'image/png',
    size: 11 * 1024 * 1024,
  });
  assert.equal(tooLarge.valid, false);
});

test('formatFileSize and formatModelScore return predictable display strings', () => {
  assert.equal(formatFileSize(512), '512 B');
  assert.equal(formatFileSize(2048), '2.0 KB');
  assert.equal(formatModelScore(0.84219), '0.8422');
  assert.equal(formatModelScore(null), '—');
});

test('buildAnalysisSummaryText includes prediction, raw score caveat, and disclaimer', () => {
  const summary = buildAnalysisSummaryText({
    id: 42,
    filename: 'uterine_042.png',
    image_thumbnail: null,
    suitable: true,
    suitability_score: 0.96,
    classification: 'Fibroid',
    model_score: 0.8123,
    gradcam_heatmap: null,
    gradcam_overlay: null,
    gradcam_layer_name: 'unet_enc_conv4',
    gradcam_available: true,
    gradcam_error: null,
    explanation: 'Passed suitability and evaluated by Hybrid U-Net + Swin.',
    suitability_model_version: 'Ultrasound_Suitability_Checker.keras',
    hybrid_model_version: 'Hybrid_UNet_Swin_Final.keras',
    created_at: '2026-12-09T12:00:00Z',
  });

  assert.ok(summary.includes('Analysis ID: #42'));
  assert.ok(summary.includes('Prediction Label: Fibroid'));
  assert.ok(summary.includes('0.8123'));
  assert.ok(summary.includes('not a clinical probability'));
  assert.ok(summary.includes('academic research prototype'));
});

test('clampComparisonPercent keeps comparison slider bounds between 0 and 100', () => {
  assert.equal(clampComparisonPercent(-15), 0);
  assert.equal(clampComparisonPercent(47.6), 48);
  assert.equal(clampComparisonPercent(150), 100);
  assert.equal(clampComparisonPercent(Number.NaN), 50);
  assert.ok(GRADCAM_BOUNDARY_NOTE.includes('does not confirm exact lesion boundaries'));
});
