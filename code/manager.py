# tri_label_ids = batch['tri_label_ids'].to(self.device)
# preds, last_hiddens = self.model(text_feats, video_feats, audio_feats, tri_label=tri_label_ids)
import torch
import torch.nn.functional as F
import logging
from torch import nn, optim
from utils.functions import restore_model, save_model, EarlyStopping
from tqdm import trange, tqdm
from utils.metrics import AverageMeter, Metrics
from torch.optim.lr_scheduler import ReduceLROnPlateau
from backbones.SubNets.FeatureNets import BERTEncoder
# from torch.optim.lr_scheduler import CosineAnnealingLR
# from transformers import get_cosine_schedule_with_warmup



__all__ = ['MULT']



# ====== 主训练类 ======
class MULT:

    def __init__(self, args, data, model):
        self.logger = logging.getLogger(args.logger_name)

        

        self.device, self.model = model.device, model.model

     

        # self.optimizer = optim.Adam(self.model.parameters(), lr=args.lr)
        # self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.1, patience=args.wait_patience)


        # self.optimizer = optim.Adam(self.model.parameters(), lr = args.lr) 
        # self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.1, patience=args.wait_patience)
        # self.optimizer = optim.RAdam(self.model.parameters(), lr=args.lr, weight_decay=1e-5) 
        self.optimizer = optim.AdamW(self.model.parameters(), lr = args.lr, weight_decay=1e-2, eps=1e-10) 
        
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=args.wait_patience) 
        # self.scheduler = get_cosine_schedule_with_warmup( self.optimizer, num_warmup_steps=len(data.mm_dataloader['train']) * 1, num_training_steps=0.05 * args.num_train_epochs )
        # self.scheduler = CosineAnnealingLR(self.optimizer, T_max=len(data.mm_dataloader['train']) * args.num_train_epochs)

        self.train_dataloader, self.eval_dataloader, self.test_dataloader = \
            data.mm_dataloader['train'], data.mm_dataloader['dev'], data.mm_dataloader['test']
        
        # self.args = args
        self.criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        self.metrics = Metrics(args)

        if args.train:
            self.best_eval_score = 0
        else:
            self.model = restore_model(self.model, args.model_output_path)

    def _train(self, args): 
        early_stopping = EarlyStopping(args)

        for epoch in trange(int(args.num_train_epochs), desc="Epoch"):
            self.model.train()
            loss_record = AverageMeter()
            
            for step, batch in enumerate(tqdm(self.train_dataloader, desc="Iteration")):
                text_feats = batch['text_feats'].to(self.device)
                video_feats = batch['video_feats'].to(self.device)
                audio_feats = batch['audio_feats'].to(self.device)
                label_ids = batch['label_ids'].to(self.device)
                tri_label_ids = batch['tri_label_ids'].to(self.device)
                

                with torch.set_grad_enabled(True):
                    # 原始
                    logits, coarse_logits = self.model(text_feats, video_feats, audio_feats)


                    # 分类损失
                    fine_loss = self.criterion(logits, label_ids)
                    coarse_loss = self.criterion(coarse_logits, tri_label_ids)
                    loss = fine_loss + coarse_loss*args.coarse_weight
                    # 对比损失

                    self.optimizer.zero_grad()
                    loss.backward()

                    if args.grad_clip != -1.0:
                        nn.utils.clip_grad_value_(
                            [param for param in self.model.parameters() if param.requires_grad], 
                            args.grad_clip
                        )

                    self.optimizer.step()
                    loss_record.update(loss.item(), label_ids.size(0))
            
            # === 验证 ===
            outputs = self._get_outputs(args, mode='eval')
            eval_score = outputs[args.eval_monitor]
            eval_loss = outputs['loss']

            self.scheduler.step(eval_loss)

            # log
            # current_lr = self.optimizer.param_groups[0]['lr']
            # self.logger.info(f"Current learning rate: {current_lr:.2e}")
            eval_results = {
                'train_loss': round(loss_record.avg, 4),
                'eval_loss': round(eval_loss, 4),
                'current_eval_score': round(eval_score, 4),
                'best_eval_score': round(early_stopping.best_score, 4),
            }
            self.logger.info("***** Epoch %s Eval results *****", str(epoch + 1))
            for key in sorted(eval_results.keys()):
                self.logger.info("  %s = %s", key, str(eval_results[key]))
            
            early_stopping(eval_score, self.model)
            if early_stopping.early_stop:
                self.logger.info(f'EarlyStopping at epoch {epoch + 1}')
                break

        self.best_eval_score = early_stopping.best_score
        self.model = early_stopping.best_model   
        
        if args.save_model:
            self.logger.info('Trained models are saved in %s', args.model_output_path)
            save_model(self.model, args.model_output_path)   

    def _get_outputs(self, args, mode='eval', return_sample_results=False, show_results=False):
        if mode == 'eval':
            dataloader = self.eval_dataloader
        elif mode == 'test':
            dataloader = self.test_dataloader
        elif mode == 'train':
            dataloader = self.train_dataloader

        self.model.eval()
        total_labels = torch.empty(0, dtype=torch.long).to(self.device)
        total_logits = torch.empty((0, args.num_labels)).to(self.device)
        loss_record = AverageMeter()

        for batch in tqdm(dataloader, desc="Iteration"):
            text_feats = batch['text_feats'].to(self.device)
            video_feats = batch['video_feats'].to(self.device)
            audio_feats = batch['audio_feats'].to(self.device)
            label_ids = batch['label_ids'].to(self.device)
            tri_label_ids = batch['tri_label_ids'].to(self.device)
            
            with torch.set_grad_enabled(False):
                logits, coarse_logits = self.model(text_feats, video_feats, audio_feats)
                total_logits = torch.cat((total_logits, logits))
                total_labels = torch.cat((total_labels, label_ids))
                loss = self.criterion(logits, label_ids) + self.criterion(coarse_logits, tri_label_ids)*args.coarse_weight 
                loss_record.update(loss.item(), label_ids.size(0))

        total_probs = F.softmax(total_logits.detach(), dim=1)
        total_preds = total_probs.argmax(dim=1)

        y_pred = total_preds.cpu().numpy()
        y_true = total_labels.cpu().numpy()

        outputs = self.metrics(y_true, y_pred, show_results=show_results)
        outputs.update({'loss': loss_record.avg})

        if return_sample_results:
            outputs.update({'y_true': y_true, 'y_pred': y_pred})

        return outputs

    def _test(self, args):
        test_results = self._get_outputs(
            args, mode='test', return_sample_results=True, show_results=True
        )
        test_results['best_eval_score'] = round(self.best_eval_score, 4)
        return test_results
