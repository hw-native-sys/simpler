; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float>, <64 x float>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__sparse_swa_vector_9(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 8896
  %3 = getelementptr float, ptr addrspace(6) %0, i64 17632
  %4 = getelementptr float, ptr addrspace(6) %0, i64 17768
  br label %5

5:                                                ; preds = %aivscope.latch, %1
  %6 = phi i64 [ %22, %aivscope.latch ], [ 0, %1 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %23

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %10 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %2, i32 0, i32 0, i32 0)
  %11 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %3, i32 0, i32 0, i32 0)
  %12 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %0, i32 0, i32 0, i32 0)
  %13 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 32)
  %14 = extractvalue { <256 x i1>, i32 } %13, 0
  %15 = extractvalue { <256 x i1>, i32 } %13, 1
  %16 = call <64 x float> @llvm.hivm.vmax.s.x.v64f32(<64 x float> %10, <64 x float> %11, <256 x i1> %9)
  %17 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %10, <64 x float> %16, <256 x i1> %9, i32 1)
  %18 = call <64 x float> @llvm.hivm.vexpdif.v64f32(<64 x float> %11, <64 x float> %16, <256 x i1> %9, i32 1)
  %19 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %12, <64 x float> %17, <256 x i1> %9)
  %20 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %19, <64 x float> %18, <256 x i1> %9)
  %21 = call <64 x float> @llvm.hivm.vdiv.s.x.v64f32(<64 x float> %17, <64 x float> %20, <256 x i1> %9)
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %21, ptr addrspace(6) %4, i32 0, i32 2, i32 0, <256 x i1> %14)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %8
  %22 = add i64 %6, 1
  br label %5, !llvm.loop !1

23:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
