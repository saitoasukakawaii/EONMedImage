"""Actual two-rank Gloo gradient accumulation versus serial reference."""
import torch
import torch.distributed as dist
from eonmedimage.ai_pipeline.distributed import initialize_ddp,synchronized_step
def main():
    torch.set_num_threads(1)
    net=torch.nn.Linear(1,1,bias=False)
    with torch.no_grad(): net.weight.fill_(.5)
    ddp,device=initialize_ddp(net,backend="gloo",device="cpu")
    try:
        rank=dist.get_rank(); world=dist.get_world_size()
        assert world==2
        opt=torch.optim.SGD(ddp.parameters(),lr=.01)
        batches=[(torch.tensor([[float(2*rank+j+1)]]),torch.tensor([[1.]])) for j in range(2)]
        loss=synchronized_step(ddp,opt,batches,torch.nn.functional.mse_loss,device=device)
        serial=torch.nn.Linear(1,1,bias=False)
        with torch.no_grad(): serial.weight.fill_(.5)
        optimizer=torch.optim.SGD(serial.parameters(),lr=.01)
        expected=torch.nn.functional.mse_loss(serial(torch.arange(1,5,dtype=torch.float32).reshape(-1,1)),torch.ones(4,1))
        expected.backward(); optimizer.step()
        torch.testing.assert_close(ddp.module.weight,serial.weight,rtol=1e-6,atol=1e-7)
        assert abs(loss-float(expected.detach()))<1e-6
        if rank==0: print("DDP_GLOO_TWO_RANK_PASS",flush=True)
    finally: dist.destroy_process_group()
if __name__=="__main__": main()
