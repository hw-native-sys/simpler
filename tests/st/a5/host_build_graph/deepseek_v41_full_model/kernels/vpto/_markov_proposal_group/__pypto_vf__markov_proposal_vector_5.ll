; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vst()

declare void @llvm.hivm.vstsx1.v64f32(<64 x float>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__markov_proposal_vector_5(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 26112
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 6464
  %5 = getelementptr float, ptr addrspace(6) %0, i64 13184
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %31, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %32

9:                                                ; preds = %6
  %10 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 5)
  %11 = extractvalue { <256 x i1>, i32 } %10, 0
  %12 = extractvalue { <256 x i1>, i32 } %10, 1
  %13 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 0, i32 0)
  %14 = call <64 x i32> @llvm.hivm.vmuls.u.x.v64i32(<64 x i32> %13, i32 16, <256 x i1> %11)
  br label %15

15:                                               ; preds = %18, %9
  %16 = phi i64 [ %29, %18 ], [ 0, %9 ]
  %17 = icmp slt i64 %16, %1
  br i1 %17, label %18, label %30

18:                                               ; preds = %15
  %19 = mul i64 %16, 80
  %20 = trunc i64 %19 to i32
  %21 = call <64 x i32> @llvm.hivm.vadds.u.x.v64i32(<64 x i32> %14, i32 %20, <256 x i1> %11)
  %22 = mul i64 %16, 8
  %23 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %3, <64 x i32> %21, <256 x i1> %11)
  %24 = call <64 x float> @llvm.hivm.vgather2.bc.v64f32(ptr addrspace(6) %0, <64 x i32> %21, <256 x i1> %11)
  call void @llvm.hivm.mem.bar.vld.vst()
  %25 = mul i64 %22, 4
  %26 = getelementptr i8, ptr addrspace(6) %4, i64 %25
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %23, ptr addrspace(6) %26, i32 0, i32 2, i32 0, <256 x i1> %11)
  call void @llvm.hivm.mem.bar.vst.vst()
  %27 = mul i64 %22, 4
  %28 = getelementptr i8, ptr addrspace(6) %5, i64 %27
  call void @llvm.hivm.vstsx1.v64f32(<64 x float> %24, ptr addrspace(6) %28, i32 0, i32 2, i32 0, <256 x i1> %11)
  call void @llvm.hivm.mem.bar.vv.all()
  %29 = add i64 %16, 1
  br label %15

30:                                               ; preds = %15
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %30
  %31 = add i64 %7, 1
  br label %6, !llvm.loop !1

32:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
