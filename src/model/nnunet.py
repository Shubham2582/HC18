# src/model/nnunet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm_type='instance', dropout=0.0):
        super(ConvBlock, self).__init__()
        
        # Select normalization layer
        if norm_type == 'batch':
            norm_layer = nn.BatchNorm2d
        elif norm_type == 'instance':
            norm_layer = nn.InstanceNorm2d
        else:
            norm_layer = None
        
        # Create layers
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = norm_layer(out_ch) if norm_layer else None
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm2 = norm_layer(out_ch) if norm_layer else None
        self.relu = nn.LeakyReLU(0.01, inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else None
        
        # Store last output for confidence branch
        self.output_features = None
        
    def forward(self, x):
        x = self.conv1(x)
        if self.norm1:
            x = self.norm1(x)
        x = self.relu(x)
        
        if self.dropout:
            x = self.dropout(x)
        
        x = self.conv2(x)
        if self.norm2:
            x = self.norm2(x)
        x = self.relu(x)
        
        if self.dropout:
            x = self.dropout(x)
        
        # Store output features
        self.output_features = x
        
        return x

class Encoder(nn.Module):
    def __init__(self, chs, norm_type='instance', dropout=0.0):
        super(Encoder, self).__init__()
        self.enc_blocks = nn.ModuleList([ConvBlock(chs[i], chs[i+1], norm_type=norm_type, dropout=dropout) 
                                         for i in range(len(chs)-1)])
        self.pool = nn.MaxPool2d(2)
    
    def forward(self, x):
        ftrs = []
        for block in self.enc_blocks[:-1]:
            x = block(x)
            ftrs.append(x)
            x = self.pool(x)
        x = self.enc_blocks[-1](x)
        ftrs.append(x)
        return ftrs

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, norm_type='instance', dropout=0.0, use_attention=True):
        super(DecoderBlock, self).__init__()
        self.use_attention = use_attention
        self.upconv = nn.ConvTranspose2d(in_ch, out_ch, kernel_size=2, stride=2)
        
        # We'll create attention gate on first forward pass if needed
        self.attention_gate = None
        
        # Double output channels for concatenation
        self.conv_block = ConvBlock(out_ch*2, out_ch, norm_type=norm_type, dropout=dropout)
        self.output_features = None
    
    def forward(self, x, skip):
        x = self.upconv(x)
        
        # Handle potential size mismatch
        if x.shape[2] != skip.shape[2] or x.shape[3] != skip.shape[3]:
            x = F.interpolate(x, size=(skip.shape[2], skip.shape[3]), 
                            mode='bilinear', align_corners=True)
            
        # Apply attention gate if enabled
        if self.use_attention:
            # Create attention gate on first forward pass
            if self.attention_gate is None:
                self.attention_gate = AttentionGate(
                    in_channels=skip.size(1),
                    gate_channels=x.size(1),
                    inter_channels=skip.size(1)//2
                ).to(x.device)
                print(f"Created attention gate with skip: {skip.size(1)}, x: {x.size(1)}")
            
            skip = self.attention_gate(skip, x)
            
        # Concatenate with skip connection
        x = torch.cat([x, skip], dim=1)
        x = self.conv_block(x)
        
        # Store output features
        self.output_features = x
        
        return x

class AttentionGate(nn.Module):
    """Attention gate that safely handles dimension mismatches"""
    def __init__(self, in_channels, gate_channels, inter_channels=None):
        super(AttentionGate, self).__init__()
        if inter_channels is None:
            inter_channels = in_channels // 2
            
        self.in_channels = in_channels
        self.gate_channels = gate_channels
        self.inter_channels = inter_channels
        
        # We'll initialize these on first forward pass to ensure correct dimensions
        self.W_g = None
        self.W_x = None
        self.psi = None
        self.relu = nn.ReLU(inplace=True)
        
    def _initialize_layers(self, x, g):
        """Initialize layers with correct dimensions on first forward pass"""
        self.W_g = nn.Sequential(
            nn.Conv2d(g.size(1), self.inter_channels, kernel_size=1),
            nn.BatchNorm2d(self.inter_channels)
        ).to(x.device)
        
        self.W_x = nn.Sequential(
            nn.Conv2d(x.size(1), self.inter_channels, kernel_size=1),
            nn.BatchNorm2d(self.inter_channels)
        ).to(x.device)
        
        self.psi = nn.Sequential(
            nn.Conv2d(self.inter_channels, 1, kernel_size=1),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        ).to(x.device)
        
        print(f"Initialized attention gate with x: {x.size(1)}, g: {g.size(1)}, inter: {self.inter_channels}")
        
    def forward(self, x, g):
        # Initialize on first forward pass
        if self.W_g is None or self.W_x is None or self.psi is None:
            self._initialize_layers(x, g)
        
        # Apply attention
        g1 = self.W_g(g)
        x1 = self.W_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        
        return x * psi

class MemoryEfficientUNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, init_features=32, depth=5, 
                 norm_type='instance', dropout=0.0, use_attention=True):
        super(MemoryEfficientUNet, self).__init__()
        
        # Calculate encoder channels with efficient channel growth
        enc_chs = [in_channels]
        for i in range(depth):
            # For phase 3, cap maximum features at 384 instead of 512
            if depth == 4:  # Phase 3 specific
                features = min(init_features * (2**i), 384)
            else:
                features = min(init_features * (2**i), 512)
            enc_chs.append(features)
        
        # Create encoder
        self.encoder = Encoder(enc_chs, norm_type, dropout)
        
        # Create decoder blocks with attention gates
        self.decoder_blocks = nn.ModuleList()
        for i in range(depth-1):
            # Input channels are from the bottleneck or previous decoder block
            in_ch = enc_chs[-1-i]
            # Output channels are from the corresponding encoder block
            out_ch = enc_chs[-2-i]
            self.decoder_blocks.append(
                DecoderBlock(in_ch, out_ch, norm_type, dropout, use_attention)
            )
        
        # Output layers
        self.head = nn.Conv2d(enc_chs[1], out_channels, kernel_size=1)
        
        # Confidence prediction head (optional)
        self.confidence_head = nn.Conv2d(enc_chs[1], 1, kernel_size=1)
        
        # Initialize weights with kaiming normalization
        self._initialize_weights()
        
        # Enable gradient checkpointing for memory efficiency
        self.use_gradient_checkpointing = False
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.InstanceNorm2d):
                if m.weight is not None:
                    nn.init.constant_(m.weight, 1)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def enable_gradient_checkpointing(self):
        """Enable gradient checkpointing to save memory"""
        self.use_gradient_checkpointing = True
    
    def forward(self, x, output_confidence=False):
        # Encoder path
        if self.use_gradient_checkpointing and self.training:
            enc_features = torch.utils.checkpoint.checkpoint(self.encoder, x)
        else:
            enc_features = self.encoder(x)
        
        # Decoder with skip connections
        decoder_x = enc_features[-1]
        
        for i, decoder_block in enumerate(self.decoder_blocks):
            skip_x = enc_features[-(i+2)]  # Corresponding encoder feature
            
            if self.use_gradient_checkpointing and self.training:
                decoder_x = torch.utils.checkpoint.checkpoint(decoder_block, decoder_x, skip_x)
            else:
                decoder_x = decoder_block(decoder_x, skip_x)
        
        # Output segmentation
        segmentation = self.head(decoder_x)
        
        # Generate confidence map if requested
        if output_confidence:
            confidence = torch.sigmoid(self.confidence_head(decoder_x))
            return segmentation, confidence
        
        return segmentation

class ConfidenceUNet(MemoryEfficientUNet):
    """U-Net with additional confidence output"""
    def __init__(self, *args, **kwargs):
        super(ConfidenceUNet, self).__init__(*args, **kwargs)
        # Add confidence head to final decoder features
        self.confidence_head = nn.Conv2d(args[0] if args else kwargs.get('init_features', 32), 1, kernel_size=1)
    
    def forward(self, x):
        # Always output both segmentation and confidence
        segmentation = super().forward(x)
        
        # Get last decoder features
        decoder_features = self.decoder_blocks[-1].output_features
        
        # Estimate confidence map
        confidence = self.confidence_head(decoder_features)
        confidence = torch.sigmoid(confidence)
        
        return segmentation, confidence