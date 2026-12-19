"""Shape, parameter-count and round-trip checks that need no dataset."""
import pytest
import torch

from efficient_cnn.evaluate import accuracy
from efficient_cnn.models import (DEEP_BLOCKS, MEDIUM_BLOCKS, SMALL_BLOCKS, TRANSFER_BLOCKS,
                                  BaselineCNN, FireNet, SeparableNet, count_parameters)
from efficient_cnn.train import fine_tune_in_stages
from face_generation.evaluate import interpolate, reconstruction_error
from face_generation.models import VAE, Discriminator, Generator
from face_generation.train import train_gan, train_vae
from sequence_models.data import (MISSING_TOKEN, corrupt_messages, recover_keystream,
                                  text_to_tokens, tokens_to_text, vigenere_encrypt)
from sequence_models.evaluate import character_accuracy
from sequence_models.models import DecrypterNetwork, SequenceClassifier
from sequence_models.train import train_classifier, train_decrypter


@pytest.mark.parametrize("use_lstm", [True, False])
def test_sequence_shapes(use_lstm):
    assert SequenceClassifier(use_lstm=use_lstm)(torch.randn(4, 40, 1)).shape == (4, 6)
    probs = DecrypterNetwork(use_lstm=use_lstm)(torch.randint(0, 27, (4, 32)))
    assert probs.shape == (4, 32, 27)
    assert torch.allclose(probs.sum(-1), torch.ones(4, 32))


def test_vigenere_round_trip():
    plain = "HEWENTALLOUTANDGAVEITHISBESTSHOT"
    cipher = vigenere_encrypt(plain, "PYTORCH")
    assert cipher == "WCPSEVHAJHIKCUSETJVKAWGLPVUAHFHH"
    assert recover_keystream(cipher, plain).startswith("PYTORCHPYTORCH")
    assert tokens_to_text(text_to_tokens(cipher)) == cipher


def test_corruption_masks_four_of_32():
    tokens = torch.randint(0, 26, (10, 32))
    corrupted = corrupt_messages(tokens)
    assert ((corrupted == MISSING_TOKEN).sum(dim=1) == 4).all()
    assert character_accuracy(tokens, tokens, corrupted)["corrupted"] == 1.0


def test_sequence_training_steps():
    x, y = torch.randn(12, 40, 1), torch.arange(12) % 6
    assert len(train_classifier(SequenceClassifier(hidden_size=8), x, y, epochs=2)) == 2
    t = torch.randint(0, 26, (6, 32))
    history = train_decrypter(DecrypterNetwork(), t, t, t, t, epochs=2)
    assert len(history["test_accuracy"]) == 2


@pytest.mark.parametrize("model, parameters", [
    (BaselineCNN(), 1_129_610),
    (FireNet(), 156_948),
    (SeparableNet(SMALL_BLOCKS, hidden_units=None), 36_554),
    (SeparableNet(MEDIUM_BLOCKS, width=0.75, hidden_units=None), 81_178),
    (SeparableNet(DEEP_BLOCKS), 287_546),
])
def test_digit_classifiers(model, parameters):
    assert count_parameters(model) == parameters
    assert model(torch.randn(2, 3, 32, 32)).shape == (2, 10)


def test_staged_fine_tuning_changes_only_chosen_blocks():
    model = SeparableNet(TRANSFER_BLOCKS, num_classes=8)
    before = {k: v.clone() for k, v in model.named_parameters()}
    loader = [(torch.randn(4, 3, 32, 32), torch.tensor([0, 1, 0, 1]))]
    fine_tune_in_stages(model, loader, n_blocks=2, epochs=1)
    changed = {k.split(".")[1] for k, v in model.named_parameters() if not torch.equal(v, before[k])}
    assert changed == {"7", "8"}
    assert 0 <= accuracy(model, loader) <= 100


def test_generative_models():
    images = torch.rand(4, 1, 64, 64)
    vae, generator = VAE(), Generator()
    reconstruction, mean, log_var = vae(images)
    assert reconstruction.shape == images.shape and mean.shape == log_var.shape == (4, 64)
    assert Discriminator()(images).shape == (4, 1)
    assert interpolate(generator, torch.randn(2, 64), torch.randn(2, 64), 5).shape == (5, 2, 1, 64, 64)
    assert len(train_vae(vae, [images], epochs=1)) == 1
    assert len(train_gan(generator, Discriminator(), [images, images], epochs=1)) == 1
    assert reconstruction_error(vae, [images]) > 0
