; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare void @llvm.hivm.sprclr(i16)

declare <32 x i8> @llvm.hivm.init.vector.align.data()

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <256 x i1> @llvm.hivm.vcmps.gt.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmps.le.u.z.v128i16(<128 x i16>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.por.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16>, <256 x i1>, i32)

declare void @llvm.hivm.mem.bar.vld.vst()

declare <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16>, ptr addrspace(6), <32 x i8>, i32, i32)

declare void @llvm.hivm.mem.bar.vv.all()

declare void @llvm.hivm.vstar(<32 x i8>, ptr addrspace(6), i32)

define void @__pypto_vf__select_compact_prefix_3(ptr addrspace(6) %0, i64 %1, i16 %2, i16 %3) #0 {
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 18464
  br label %6

6:                                                ; preds = %aivscope.latch, %4
  %7 = phi i64 [ %32, %aivscope.latch ], [ 0, %4 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %33

9:                                                ; preds = %6
  %10 = getelementptr i16, ptr addrspace(6) %0, i64 0
  call void @llvm.hivm.sprclr(i16 74)
  %11 = call <32 x i8> @llvm.hivm.init.vector.align.data()
  %12 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %13

13:                                               ; preds = %17, %9
  %14 = phi i64 [ %30, %17 ], [ 0, %9 ]
  %15 = phi <32 x i8> [ %29, %17 ], [ %11, %9 ]
  %16 = icmp slt i64 %14, %1
  br i1 %16, label %17, label %31

17:                                               ; preds = %13
  %18 = mul i64 %14, 128
  %19 = getelementptr i16, ptr addrspace(6) %5, i64 %18
  %20 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %19, i32 0, i32 0, i32 0)
  %21 = trunc i64 %18 to i16
  %22 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 %21, i32 0)
  %23 = call <256 x i1> @llvm.hivm.vcmps.gt.u.z.v128i16(<128 x i16> %20, i16 127, <256 x i1> %12)
  %24 = call <256 x i1> @llvm.hivm.vcmps.eq.u.z.v128i16(<128 x i16> %20, i16 %2, <256 x i1> %23)
  %25 = call <256 x i1> @llvm.hivm.vcmps.gt.u.z.v128i16(<128 x i16> %20, i16 %2, <256 x i1> %23)
  %26 = call <256 x i1> @llvm.hivm.vcmps.le.u.z.v128i16(<128 x i16> %22, i16 %3, <256 x i1> %24)
  %27 = call <256 x i1> @llvm.hivm.por.z(<256 x i1> %25, <256 x i1> %26, <256 x i1> %12)
  %28 = call <128 x i16> @llvm.hivm.vsqz.x.v128i16(<128 x i16> %22, <256 x i1> %27, i32 1)
  call void @llvm.hivm.mem.bar.vld.vst()
  %29 = call <32 x i8> @llvm.hivm.vstur.v128i16(<128 x i16> %28, ptr addrspace(6) %10, <32 x i8> %15, i32 1, i32 0)
  call void @llvm.hivm.mem.bar.vv.all()
  %30 = add i64 %14, 1
  br label %13

31:                                               ; preds = %13
  call void @llvm.hivm.mem.bar.vv.all()
  call void @llvm.hivm.vstar(<32 x i8> %15, ptr addrspace(6) %10, i32 0)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %31
  %32 = add i64 %7, 1
  br label %6, !llvm.loop !1

33:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
