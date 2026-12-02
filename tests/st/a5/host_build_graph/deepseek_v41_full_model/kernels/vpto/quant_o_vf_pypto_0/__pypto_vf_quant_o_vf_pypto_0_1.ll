; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vnot.x.v64i32(<64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vcmax.u.x.v64i32(<64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32>, <256 x i1>, i32)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf_quant_o_vf_pypto_0_1(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i32, ptr addrspace(6) %0, i64 20480
  br label %4

4:                                                ; preds = %aivscope.latch, %2
  %5 = phi i64 [ %51, %aivscope.latch ], [ 0, %2 ]
  %6 = icmp slt i64 %5, 1
  br i1 %6, label %7, label %52

7:                                                ; preds = %4
  %8 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %9 = mul i64 %1, 4
  %10 = add i64 %9, 63
  %11 = sdiv i64 %10, 64
  %12 = mul i64 %11, 64
  %13 = icmp ne i64 %10, %12
  %14 = icmp slt i64 %10, 0
  %15 = icmp ne i1 %14, false
  %16 = and i1 %13, %15
  %17 = add i64 %11, -1
  %18 = select i1 %16, i64 %17, i64 %11
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 16843009, <256 x i1> %8, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -2139062144, <256 x i1> %8, i32 1)
  %21 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %8, i32 1)
  br label %22

22:                                               ; preds = %26, %7
  %23 = phi i64 [ %47, %26 ], [ 0, %7 ]
  %24 = phi <64 x i32> [ %46, %26 ], [ %21, %7 ]
  %25 = icmp slt i64 %23, %18
  br i1 %25, label %26, label %48

26:                                               ; preds = %22
  %27 = mul i64 %23, 64
  %28 = sub i64 %9, %27
  %29 = icmp slt i64 %28, 64
  %30 = select i1 %29, i64 %28, i64 64
  %31 = trunc i64 %30 to i32
  %32 = icmp sgt i32 %31, 0
  %33 = select i1 %32, i32 %31, i32 0
  %34 = icmp ult i32 %33, 64
  %35 = select i1 %34, i32 %33, i32 64
  %36 = call { <256 x i1>, i32 } @llvm.hivm.plt.b32.v300(i32 %35)
  %37 = extractvalue { <256 x i1>, i32 } %36, 0
  %38 = extractvalue { <256 x i1>, i32 } %36, 1
  %39 = mul i64 %27, 4
  %40 = getelementptr i8, ptr addrspace(6) %3, i64 %39
  %41 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %40, i32 0, i32 0, i32 0)
  %42 = call <64 x i32> @llvm.hivm.vsub.u.x.v64i32(<64 x i32> %41, <64 x i32> %19, <256 x i1> %37)
  %43 = call <64 x i32> @llvm.hivm.vnot.x.v64i32(<64 x i32> %41, <256 x i1> %37)
  %44 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %42, <64 x i32> %43, <256 x i1> %37)
  %45 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %44, <64 x i32> %20, <256 x i1> %37)
  %46 = call <64 x i32> @llvm.hivm.vor.x.v64i32(<64 x i32> %24, <64 x i32> %45, <256 x i1> %8)
  %47 = add i64 %23, 1
  br label %22

48:                                               ; preds = %22
  %49 = call <64 x i32> @llvm.hivm.vcmax.u.x.v64i32(<64 x i32> %24, <256 x i1> %8)
  %50 = call <64 x i32> @llvm.hivm.vdup.z.v64i32(<64 x i32> %49, <256 x i1> %8, i32 1)
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %50, ptr addrspace(6) %0, i32 0, i32 2, i32 0, <256 x i1> %8)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %48
  %51 = add i64 %5, 1
  br label %4, !llvm.loop !1

52:                                               ; preds = %4
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
